"""Pure statistics and credit of the deployed ALFWorld R2 (gradus-20261106a).

Source core SHA256: e1b3f5b5752577a54ef1d562768745aa36e82a229e6ed2183275d9acf8c62f6d
The environment supplies instruction-grounded states, candidate entities and
reveal events. No task reward/HTML/parser or optimizer lives in this module.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
import math


def entity_class(instance):
    return instance.rsplit(' ', 1)[0]


@dataclass
class Trace:
    task_uid: str
    group_uid: str
    trajectory_uid: str
    success: bool
    complete: bool
    steps: list
    instruction: str
    room: tuple
    states: list = field(default_factory=list)
    noops: list = field(default_factory=list)
    reveals: list = field(default_factory=list)
    sightings: list = field(default_factory=list)
    skeleton: str = ''
    slots: dict = field(default_factory=dict)
    format_valids: list = field(default_factory=list)
    return_navs: list = field(default_factory=list)
    terminal_buys: list = field(default_factory=list)


def empty_stats():
    return dict(order={}, occurs={}, successes={}, visited={}, reveals={}, sightings={}, buys={})


def loop_erased(states):
    """Erase every cycle that returns to an earlier state (detours on a success path)."""
    path, index = [], {}
    for key in states:
        if key in index:
            cut = index[key] + 1
            for dropped in path[cut:]:
                index.pop(dropped, None)
            del path[cut:]
        else:
            index[key] = len(path)
            path.append(key)
    return path


def add_trace_stats(stats, trace):
    """Order statistics from successes, occurrence and sighting counts from all."""
    distinct = list(dict.fromkeys(trace.states[:-1] if trace.success else trace.states))
    occurs = stats['occurs'].setdefault(trace.skeleton, {})
    for key in distinct:
        occurs[key] = occurs.get(key, 0) + 1
    if trace.success and distinct:
        stats['successes'][trace.skeleton] = stats['successes'].get(trace.skeleton, 0) + 1
        # Raw path, before loop erasure: a state a success passed through is not
        # off-path even when the loop erasure below drops it.
        visited = stats['visited'].setdefault(trace.skeleton, {})
        for key in set(trace.states):
            visited[key] = visited.get(key, 0) + 1
        order = stats['order'].setdefault(trace.skeleton, {})
        path = loop_erased(trace.states[:-1])
        n = len(path)
        for i, key in enumerate(path):
            total, count = order.get(key, (0.0, 0))
            order[key] = (total + i / n, count + 1)
        if trace.terminal_buys and trace.terminal_buys[-1]:
            # The state this success bought from (the adapter repeats it as the terminal state).
            buys = stats.setdefault('buys', {}).setdefault(trace.skeleton, {})
            buys[trace.states[-1]] = buys.get(trace.states[-1], 0) + 1
    for host, listed in trace.sightings:
        r = entity_class(host)
        stats['reveals'][r] = stats['reveals'].get(r, 0) + 1
        for c in listed:
            row = stats['sightings'].setdefault(c, {})
            row[r] = row.get(r, 0) + 1


def merge_stats(parts):
    merged = empty_stats()
    for part in parts:
        for skel, table in part['order'].items():
            dest = merged['order'].setdefault(skel, {})
            for key, (total, count) in table.items():
                t0, c0 = dest.get(key, (0.0, 0))
                dest[key] = (t0 + total, c0 + count)
        for skel, table in part['occurs'].items():
            dest = merged['occurs'].setdefault(skel, {})
            for key, count in table.items():
                dest[key] = dest.get(key, 0) + count
        for skel, count in part.get('successes', {}).items():
            merged['successes'][skel] = merged['successes'].get(skel, 0) + count
        for skel, table in part['visited'].items():
            dest = merged['visited'].setdefault(skel, {})
            for key, count in table.items():
                dest[key] = dest.get(key, 0) + count
        for skel, table in part.get('buys', {}).items():
            dest = merged['buys'].setdefault(skel, {})
            for key, count in table.items():
                dest[key] = dest.get(key, 0) + count
        for r, count in part['reveals'].items():
            merged['reveals'][r] = merged['reveals'].get(r, 0) + count
        for c, row in part['sightings'].items():
            dest = merged['sightings'].setdefault(c, {})
            for r, count in row.items():
                dest[r] = dest.get(r, 0) + count
    return merged


# ---------------------------------------------------------------------------
# Learned orders
# ---------------------------------------------------------------------------

@dataclass
class OrderTables:
    ranks: dict          # skeleton -> {state key: rank (1..R)}
    sizes: dict          # skeleton -> R
    off_path: dict       # skeleton -> set of state keys
    search: dict         # object class -> {receptacle class: weight in (0,1]}
    ready: dict = field(default_factory=dict)  # skeleton -> state keys most successes bought from

    def diagnostics(self, top=8):
        return dict(
            skeletons=len(self.ranks),
            ranked_states=sum(len(v) for v in self.ranks.values()),
            off_path_states=sum(len(v) for v in self.off_path.values()),
            ready_states=sum(len(v) for v in self.ready.values()),
            search_object_classes=len(self.search),
            orders={s: [k for k, _ in sorted(r.items(), key=lambda kv: kv[1])][:top]
                    for s, r in sorted(self.ranks.items())},
        )


def build_tables(stats, config):
    ranks, sizes, off_path, ready = {}, {}, {}, {}
    for skel, table in stats['order'].items():
        # Landmarks: states most successful donors pass through.  Detours that
        # only some successes take are left unranked (credit holds through them).
        need = max(config.min_success_support,
                   math.ceil(config.landmark_fraction * stats['successes'].get(skel, 0)))
        ranked = [(total / count, key) for key, (total, count) in table.items() if count >= need]
        ranked.sort()
        if ranked:
            ranks[skel] = {key: i + 1 for i, (_, key) in enumerate(ranked)}
            sizes[skel] = len(ranked)
            # Same support rule as a landmark, applied to the state the purchase was made from.
            bought = {key for key, n in stats.get('buys', {}).get(skel, {}).items() if n >= need}
            if bought:
                ready[skel] = bought
    for skel, occurs in stats['occurs'].items():
        successful = stats['visited'].get(skel, {})
        off = {key for key, n in occurs.items() if n >= config.off_path_support and key not in successful}
        if off:
            off_path[skel] = off
    search = {}
    eligible = {r for r, n in stats['reveals'].items() if n >= config.min_reveals}
    for c, row in stats['sightings'].items():
        if eligible and row:
            search[c] = _search_weights({r: row.get(r, 0) / stats['reveals'][r] for r in eligible})
    return OrderTables(ranks, sizes, off_path, search, ready)


def _search_weights(rates):
    """weight = 1 - rank/n by descending rate; equal rates share their mean rank."""
    weights, ahead = {}, 0
    for _, tied in groupby(sorted(rates, key=lambda r: -rates[r]), key=rates.get):
        tied = list(tied)
        weights.update(dict.fromkeys(tied, 1.0 - (ahead + (len(tied) - 1) / 2) / len(rates)))
        ahead += len(tied)
    return weights


def potentials(trace, tables, config):
    """Lexicographic ordinal potential for s_0..s_T; C2 rank first, C3 second."""
    ranks = tables.ranks.get(trace.skeleton, {})
    size = tables.sizes.get(trace.skeleton, 0)
    off = tables.off_path.get(trace.skeleton, set())
    objects = [c for c in trace.slots if c in tables.search]
    weights = {}
    for r in trace.room:
        rc = entity_class(r)
        w = max((tables.search[c].get(rc, config.unranked_search_weight) for c in objects),
                default=config.unranked_search_weight)
        weights[r] = w
    norm = sum(weights.values())
    revealed, cover = 0.0, []
    for new in trace.reveals:
        revealed += sum(weights.get(r, 0.0) for r in new)
        cover.append(revealed / norm if norm > 0 else 0.0)
    values, component, unknown = [], None, 0
    for key, c3 in zip(trace.states, cover):
        if key in ranks:
            component = ranks[key]
        elif key in off:
            component = 0
        else:
            unknown += 1
            if component is None:
                component = 0
        values.append((component + config.search_epsilon * c3) / (size + 1))
    if trace.success:
        values[-1] = 1.0 + config.search_epsilon / (size + 1)
    return values, unknown


def stages(trace, tables):
    """Rank component of the potential at s_0..s_T: a landmark's rank, 0 off the success paths, else the value held."""
    ranks = tables.ranks.get(trace.skeleton, {})
    off = tables.off_path.get(trace.skeleton, set())
    out, component = [], None
    for key in trace.states:
        if key in ranks:
            component = ranks[key]
        elif key in off or component is None:
            component = 0
        out.append(component)
    return out


def group_membership(traces, expected_group_size=8):
    groups=defaultdict(list)
    seen=set()
    for trace in traces:
        if trace.trajectory_uid in seen:
            raise ValueError('Duplicate original trajectory before batch adjustment')
        seen.add(trace.trajectory_uid)
        groups[trace.group_uid].append(trace)
    flags={}
    for uid,group in groups.items():
        if len(group)!=expected_group_size:
            raise ValueError(f'Incomplete original task group {uid}: {len(group)}')
        if len({t.task_uid for t in group})!=1:
            raise ValueError('Task group contains more than one task')
        for trace in group:
            if not trace.success and not trace.complete:
                raise ValueError('A truncated unsuccessful rollout cannot be classified all-failed')
        flags[uid]=not any(t.success for t in group)
    return groups,flags


def center_within_bucket(values):
    """Specification T2-2: action-weighted centering with a variance floor."""
    if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite auxiliary credit')
    if len(values)<2:return [0.0]*len(values)
    mean=sum(values)/len(values)
    centered=[v-mean for v in values]
    if math.fsum(v*v for v in centered)/len(centered)<=1e-12:
        return [0.0]*len(values)
    return centered


def budget_bucket(step_id, horizon):
    """Relative form of ALF's [1,10], [11,25], [26,50] buckets."""
    if not 0 <= step_id < horizon:
        raise ValueError('Decision index outside horizon')
    return 0 if step_id < math.ceil(.2 * horizon) else 1 if step_id < math.ceil(.5 * horizon) else 2


def credit(traces, history, config, credit_config, group_size, horizon, table_transform=None, centered_transform=None):
    groups, af = group_membership(traces, group_size)
    current = empty_stats()
    for t in traces:
        if not af[t.group_uid]:
            add_trace_stats(current, t)
    tables = build_tables(merge_stats(list(history) + [current]), config)
    if table_transform is not None:
        tables = table_transform(tables)
    cfg = credit_config
    raw, deltas, centered = {}, {}, {}
    gate_invalid = getattr(cfg, 'gate_invalid_noop', False)
    return_mode = getattr(cfg, 'return_credit_mode', 'none')
    neutral_buy = getattr(cfg, 'neutral_terminal_buy', False)
    intervention = gate_invalid or return_mode != 'none' or neutral_buy
    gate_pass = getattr(cfg, 'gate_propagation', 'cut') == 'pass'
    commit = getattr(cfg, 'commit_bucket', False)
    terminal_mode = getattr(cfg, 'terminal_delta', 'none')
    terminal = terminal_mode in ('purchase', 'outcome', 'ending')
    # ending: an action is blamed against a better action somebody took, never against doing nothing. A purchase made
    # too early is worth what a no-op there is worth (zero); it loses to choosing the option at the same state, to
    # purchases made from better states and to trajectories that ended better. Not buying at all is what costs a rank.
    forgiving = terminal_mode == 'ending'
    praise_needs_progress = getattr(cfg, 'praise', 'any') == 'progress'
    timeouts = capped = 0
    # A format-valid action that changed nothing stays a bucket member worth zero and can only be blamed.
    noop_negative = gate_invalid and getattr(cfg, 'noop_credit', 'gated') == 'negative'
    soft = set()
    # A format-invalid response is exempt from nothing: the environment executed what it parsed out of it, so the
    # action is valued like a valid one and its credit is capped at zero. Exempting it made a malformed response the
    # one way to escape blame (v3.1: the valid-action ratio stopped near 0.82).
    format_negative = noop_negative and getattr(cfg, 'format_credit', 'gated') == 'negative'
    blamed_only, format_capped = set(), 0
    # v3.2 blamed a purchase made too early on one action and a timeout almost only on the last one, so staying put
    # was the best-paid choice at every state before the last and the policy stopped buying. Repairs besides `ending`:
    # every action taken at the state the episode ended in declined the same purchase and carries the timeout in full;
    # and, as GiGPO does with real returns, whole trajectories of an all-failed group are also compared by how they
    # ended (a purchase by the potential of the state bought from, no purchase below every purchase).
    timeout_at_state = terminal_mode in ('outcome', 'ending') and getattr(cfg, 'timeout_charge', 'decayed') == 'state'
    episode_mode = getattr(cfg, 'episode_credit', 'none') in ('outcome', 'position')
    episode_by_position = getattr(cfg, 'episode_credit', 'none') == 'position'
    endings, episode = defaultdict(list), {}
    timeout_state_actions = episode_purchases = episode_timeouts = episode_groups = episode_capped = 0
    ready_buys = premature_buys = 0
    commits = defaultdict(list)
    excluded, gate_reasons = set(), {}
    clipped_return_deltas = 0
    anchors = defaultdict(list)
    unknown_states = af_states = 0
    for t in traces:
        for step in t.steps:
            uid = step['action_uid']
            if uid in raw:
                raise ValueError('Duplicate original action identity')
            raw[uid] = deltas[uid] = centered[uid] = 0.0
        if not af[t.group_uid]:
            continue
        phi, unknown = potentials(t, tables, config)
        unknown_states += unknown
        af_states += len(phi)
        d = [config.difference_gamma * phi[i + 1] - phi[i] for i in range(len(t.steps))]
        real = list(d)  # the state change that actually happened, before any gate zeroes it
        if intervention:
            if not all(len(v) == len(t.steps) for v in (t.noops, t.format_valids, t.return_navs, t.terminal_buys)):
                raise ValueError('Credit intervention requires per-action adapter metadata')
            for i, step in enumerate(t.steps):
                uid = step['action_uid']
                reasons = []
                if gate_invalid and t.noops[i] and not (noop_negative and (t.format_valids[i] or format_negative)):
                    reasons.append('semantic_noop')
                if gate_invalid and not t.format_valids[i] and not format_negative:
                    reasons.append('format_invalid')
                if return_mode == 'neutral' and t.return_navs[i]:
                    reasons.append('return_navigation')
                if neutral_buy and t.terminal_buys[i]:
                    reasons.append('terminal_buy')
                if reasons:
                    excluded.add(uid)
                    gate_reasons[uid] = reasons
                    d[i] = 0.0
                elif noop_negative and t.noops[i]:
                    soft.add(uid)
                    d[i] = 0.0
                elif return_mode == 'negative_delta_clip' and t.return_navs[i] and d[i] < 0:
                    d[i] = 0.0
                    clipped_return_deltas += 1
                if format_negative and not t.format_valids[i] and uid not in excluded:
                    blamed_only.add(uid)
        tail = 0.0
        aux = [0.0] * len(d)
        for i in reversed(range(len(d))):
            if t.steps[i]['action_uid'] in excluded or t.steps[i]['action_uid'] in soft:
                if gate_pass:
                    # The gated action earns nothing itself, but the state change it caused and the later progress
                    # still reach earlier actions. Otherwise an earlier action's credit would depend on whether
                    # its successor happened to be gated (measured: first search +0.92 vs -0.36).
                    tail = real[i] + cfg.gamma * cfg.lambda_aux * tail
                    aux[i] = 0.0
                else:
                    # No auxiliary signal at this action or propagation through it.
                    tail = aux[i] = 0.0
                continue
            # A no-op cuts its own outgoing GAE edge: it cannot inherit later progress.
            decay = 0.0 if t.noops[i] else cfg.lambda_aux
            tail = d[i] + cfg.gamma * decay * tail
            aux[i] = tail
        last = len(t.steps) - 1
        if terminal and len(t.terminal_buys) == len(t.steps) and tables.ranks.get(t.skeleton):
            # How the episode ended is a decision too, and the state potential cannot see it: a failed purchase and
            # a timeout both leave the state unchanged. Neither value is propagated to the actions that brought the
            # trajectory to this state; it belongs to the actions that decided what to do with it.
            size = tables.sizes[t.skeleton]
            if t.terminal_buys[last]:
                if t.steps[last]['action_uid'] not in excluded:
                    # Read the purchase against where successes buy: from such a state it completes the path (one
                    # rank up); from anywhere else it gives up the ranks still missing.
                    if t.states[last] in tables.ready.get(t.skeleton, ()):
                        aux[last] += 1.0 / (size + 1)
                        ready_buys += 1
                    else:
                        aux[last] += 0.0 if forgiving else (stages(t, tables)[last] - size) / (size + 1)
                        premature_buys += 1
            elif terminal_mode in ('outcome', 'ending'):
                # Running out of steps is one rank worse than buying from the same state would have been. It is
                # charged to the closing run of actions that made no progress, the last one in full and each earlier
                # one discounted like any later consequence.
                value = -1.0 / (size + 1) if forgiving else (stages(t, tables)[-1] - size - 1) / (size + 1)
                weight, sitting = 1.0, timeout_at_state
                for i in reversed(range(len(t.steps))):
                    if real[i] > 0:
                        break
                    if sitting and t.states[i] != t.states[-1]:
                        # First action before the run that sat at the final state: one step removed from it.
                        sitting = False
                        if i != last:
                            weight *= cfg.gamma * cfg.lambda_aux
                    if t.steps[i]['action_uid'] not in excluded:
                        aux[i] += value * weight
                        timeout_state_actions += sitting and i != last
                    if not sitting:
                        weight *= cfg.gamma * cfg.lambda_aux
                timeouts += 1
        if episode_mode and len(t.terminal_buys) == len(t.steps) and getattr(config, 'control', 'none') != 'coverage_only':
            # Where the trajectory ended. A WebShop episode can only succeed through a purchase, so one that never buys
            # sits a rank below every purchase whatever state it reached; its progress is paid at the step level. This
            # needs no donors: for a task shape without a rank table the potential is the search coverage alone and a
            # rank is the whole path, which leaves "bought or not" as the comparison.
            size = tables.sizes.get(t.skeleton, 0)
            if t.terminal_buys[last]:
                ended = phi[last] + (1.0 / (size + 1) if t.states[last] in tables.ready.get(t.skeleton, ()) else 0.0)
                episode_purchases += 1
            else:
                ended = (phi[-1] if episode_by_position else 0.0) - 1.0 / (size + 1)
                episode_timeouts += 1
            endings[t.group_uid].append((t, ended))
        for i, step in enumerate(t.steps):
            uid = step['action_uid']
            raw[uid], deltas[uid] = aux[i], d[i]
            anchors[(t.group_uid, t.states[i])].append((uid, step['step_id']))
            if commit and uid not in excluded and len(t.terminal_buys) == len(t.steps) and t.terminal_buys[i]:
                commits[t.group_uid].append((uid, phi[i]))
    buckets = defaultdict(list)
    anchor_sizes = []
    for (group, state), members in anchors.items():
        anchor_sizes.append(len(members))
        if len(members) >= 2:
            buckets[('anchor', group, state)] = [uid for uid, _step in members]
        else:
            uid, step_id = members[0]
            buckets[('bucket', group, budget_bucket(step_id, horizon))].append(uid)
    zero_variance = 0
    for members in buckets.values():
        # Keep the original anchor/fallback assignment. Removing an ineligible
        # member must not create a new cross-state fallback comparison.
        eligible = [uid for uid in members if uid not in excluded]
        values = center_within_bucket([raw[uid] for uid in eligible])
        if centered_transform is not None:
            values = centered_transform(values, eligible)
        if not any(values):
            zero_variance += 1
        for uid, v in zip(eligible, values):
            centered[uid] = min(v, 0.0) if uid in soft else v
    commit_buckets = 0
    for members in commits.values():
        # A purchase ends the episode, so it has no state change of its own. Its state anchor (above) says which
        # action was better at that state. This second term says which state was better to buy from: within an
        # all-failed group, purchases are compared with each other by the stage of the state they were made from.
        values = center_within_bucket([stage for _uid, stage in members])
        if any(values):
            commit_buckets += 1
        for (uid, _stage), v in zip(members, values):
            centered[uid] += v
    as_if_valid = {uid: centered[uid] for uid in blamed_only}
    for uid in blamed_only:
        if centered[uid] > 0:
            centered[uid] = 0.0
            format_capped += 1
    af_uids = [s['action_uid'] for t in traces if af[t.group_uid] for s in t.steps]
    if praise_needs_progress:
        # Centering makes the least bad action of a bucket positive. Being least bad is not progress: an action
        # whose own value is zero or negative can be blamed against better peers but is never rewarded.
        for uid in af_uids:
            if raw[uid] <= 0 and centered[uid] > 0:
                centered[uid] = 0.0
                capped += 1
    if format_negative:
        # What the same action would have received as a valid response (analysis only).
        as_if_valid = {uid: 0.0 if praise_needs_progress and raw[uid] <= 0 and v > 0 else v for uid, v in as_if_valid.items()}
    if episode_mode:
        for members in endings.values():
            # Action-weighted mean, as GiGPO takes its episode mean over the rows of a group: the term sums to zero
            # over the group's actions.
            weights = [len(t.steps) for t, _ in members]
            mean = sum(w * e for w, (_, e) in zip(weights, members)) / sum(weights)
            if sum(w * (e - mean) ** 2 for w, (_, e) in zip(weights, members)) / sum(weights) <= 1e-12:
                continue
            episode_groups += 1
            for t, ended in members:
                for step in t.steps:
                    uid = step['action_uid']
                    if uid not in excluded:
                        episode[uid] = cfg.episode_weight * (ended - mean)
                        centered[uid] += episode[uid]
                        if uid in as_if_valid:
                            as_if_valid[uid] += episode[uid]
        for uid in soft | blamed_only:
            # Belonging to a trajectory that ended better does not make a no-op or a malformed response worth repeating.
            if centered[uid] > 0:
                centered[uid] = 0.0
                episode_capped += 1
        as_if_valid = {uid: min(v, 0.0) if uid in soft else v for uid, v in as_if_valid.items()}
    diagnostics = dict(
        groups=len(groups), af_groups=sum(af.values()), actions=len(raw), af_actions=len(af_uids),
        nonzero_raw_aux=sum(raw[u] != 0 for u in af_uids),
        nonzero_centered_actions=sum(centered[u] != 0 for u in af_uids),
        centered_actions_positive=sum(centered[u] > 0 for u in af_uids),
        centered_actions_negative=sum(centered[u] < 0 for u in af_uids),
        anchor_buckets=sum(1 for k in buckets if k[0] == 'anchor'),
        fallback_buckets=sum(1 for k in buckets if k[0] == 'bucket'),
        commit_buckets=commit_buckets,
        singleton_anchor_ratio=(sum(1 for n in anchor_sizes if n == 1) / len(anchor_sizes)) if anchor_sizes else 0.0,
        zero_variance_buckets=zero_variance,
        unknown_state_ratio=(unknown_states / af_states) if af_states else 0.0,
        donor_iterations=len(history),
        **{k: v for k, v in tables.diagnostics().items() if k != 'orders'})
    result = dict(centered=centered, raw=raw, deltas=deltas, af=af, diagnostics=diagnostics, tables=tables)
    if intervention:
        diagnostics.update(
            auxiliary_excluded_actions=len(excluded),
            auxiliary_excluded_format=sum('format_invalid' in v for v in gate_reasons.values()),
            auxiliary_excluded_noop=sum('semantic_noop' in v for v in gate_reasons.values()),
            auxiliary_excluded_return=sum('return_navigation' in v for v in gate_reasons.values()),
            auxiliary_excluded_buy=sum('terminal_buy' in v for v in gate_reasons.values()),
            auxiliary_return_negative_deltas_clipped=clipped_return_deltas,
        )
        result['gate_reasons'] = gate_reasons
    if terminal:
        diagnostics.update(terminal_ready_buys=ready_buys, terminal_premature_buys=premature_buys, terminal_timeouts=timeouts)
    if praise_needs_progress:
        diagnostics.update(praise_capped_actions=capped)
    if noop_negative:
        diagnostics.update(one_sided_noop_actions=len(soft), one_sided_noop_negative=sum(centered[u] < 0 for u in soft))
        result['one_sided'] = soft
    if format_negative:
        diagnostics.update(one_sided_format_actions=len(blamed_only), one_sided_format_capped=format_capped,
                           one_sided_format_negative=sum(centered[u] < 0 for u in blamed_only))
        result['one_sided_format'] = blamed_only
        result['format_as_if_valid'] = as_if_valid   # analysis only: the credit of the same action in a valid response
    if timeout_at_state:
        diagnostics.update(timeout_state_actions=timeout_state_actions)
    if episode_mode:
        diagnostics.update(episode_groups=episode_groups, episode_purchases=episode_purchases,
                           episode_timeouts=episode_timeouts, episode_capped_actions=episode_capped)
        result['episode'] = episode   # analysis only: the trajectory-level part of each action's credit
    return result

