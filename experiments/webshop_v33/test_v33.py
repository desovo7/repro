"""CPU tests for the v3.3 changes: the timeout charged to every action at the final state and the episode-level
comparison of endings; and for `terminal_delta: ending`, a variant that was tried and not adopted.

Run: python3 -I test_v33.py   (the inherited suites are test_v32.py, test_v31.py, test_v3.py and test_intervention.py)
"""
import copy
from dataclasses import replace
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / 'webshop'
spec = importlib.util.spec_from_file_location('v33_ws', PACKAGE / '__init__.py', submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
sys.modules['v33_ws'] = module
spec.loader.exec_module(module)
core = importlib.import_module('v33_ws.core')
fixtures = importlib.import_module('v33_ws.test_webshop')

V32 = core.Config(gate_invalid_noop=True, instruction_parser='v2', gate_propagation='pass', commit_bucket=True,
                  terminal_delta='outcome', noop_credit='negative', praise='progress', format_credit='negative')
SITTING = replace(V32, timeout_charge='state')
EPISODE = replace(V32, episode_credit='outcome')
# The episode term ranks purchases by the state bought from for every action of the trajectory, so the purchase-only
# comparison (commit_bucket) is switched off in v3.3.
V33 = replace(V32, timeout_charge='state', episode_credit='outcome', commit_bucket=False)
# Not adopted: an early purchase worth zero instead of the ranks it gave up. On real traces it put buying above
# choosing the option at the same state (oral/evidence/obs/webshop_v33/pressure, files *_ending.json).
ENDING = replace(V32, terminal_delta='ending')
FORGIVING = replace(V33, terminal_delta='ending')
RANK = 1 / 5   # donors below rank four states: home, results, item with red offered, item with red chosen
DECAY = 0.98 * 0.5


def donors(iteration=1):
    return [fixtures.fixture(str(i), True, True, iteration) for i in range(8)]


def failures(iteration=2, mutate=None, long=lambda i: bool(i % 2)):
    """Odd trajectories choose red, click it again and buy; even ones buy without choosing."""
    raws = [fixtures.fixture(str(i), False, long(i), iteration) for i in range(8)]
    for r in raws:
        r['group_uid'] = 'failed'
    if mutate:
        mutate(raws)
    return raws


def run(cfg, mutate=None, long=lambda i: bool(i % 2), with_donors=True):
    engine = core.CreditEngine(cfg)
    iteration = 1
    if with_donors:
        engine.prepare(donors(1), 1)
        engine.commit(1)
        iteration = 2
    raws = failures(iteration, mutate, long)
    return engine, raws, engine.prepare(copy.deepcopy(raws), iteration)


def uid(raws, trajectory, step):
    return raws[trajectory]['steps'][step]['action_uid']


def total(result, raws, trajectory):
    return sum(result['centered'][s['action_uid']] for s in raws[trajectory]['steps'])


def stall(raws, state='chosen', trajectory=1):
    """The trajectory never buys: after choosing red (or, with state='offered', right after opening) it repeats a click."""
    keep = 3 if state == 'chosen' else 2
    action = 'click[red]' if state == 'chosen' else 'click[green]'
    r = raws[trajectory]
    template = dict(r['steps'][2], action=action, observation_before=fixtures.ITEM, observation_after=fixtures.ITEM,
                    environment_done=False, won=False)
    r['steps'] = r['steps'][:keep] + [dict(template, step_id=i, action_uid=f'{r["iteration_id"]}:{trajectory}:{i}')
                                      for i in range(keep, 15)]


def retreat(raws):
    """Trajectory 1 opens the product, goes back to the search page and sits there until the horizon."""
    r = raws[1]
    back = dict(r['steps'][2], action='click[back to search]', observation_before=fixtures.ITEM,
                observation_after=fixtures.HOME, environment_done=False, won=False)
    idle = dict(back, action='click[green]', observation_before=fixtures.HOME, observation_after=fixtures.HOME,
                available_before=dict(has_search_bar=True, clickables=[]))
    r['steps'] = r['steps'][:2] + [back] + [dict(idle, step_id=i, action_uid=f'2:1:{i}') for i in range(3, 15)]


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_v32_behaviour_and_unknown_modes_are_rejected(self):
        self.assertEqual((core.Config().timeout_charge, core.Config().episode_credit, core.Config().episode_weight),
                         ('decayed', 'none', 1.0))
        with self.assertRaises(ValueError):
            replace(V32, timeout_charge='flat')
        with self.assertRaises(ValueError):
            replace(V32, episode_credit='score')
        with self.assertRaises(ValueError):
            replace(V32, episode_credit='outcome', episode_weight=0.0)
        with self.assertRaises(ValueError):
            core.Config(gate_invalid_noop=True, timeout_charge='state')        # no timeout term to charge

    def test_switches_off_reproduce_v32(self):
        def mutate(raws):
            stall(raws)
            stall(raws, 'offered', 4)
            raws[0]['steps'][2]['format_valid'] = False
            raws[3]['steps'][1]['format_valid'] = False
        _, _, old = run(V32, mutate)
        _, _, new = run(replace(V33, timeout_charge='decayed', episode_credit='none', commit_bucket=True), mutate)
        self.assertEqual((old['raw'], old['centered'], old['gate_reasons'], old['diagnostics']),
                         (new['raw'], new['centered'], new['gate_reasons'], new['diagnostics']))
        self.assertNotIn('episode', new)

    def test_a_v32_checkpoint_is_refused(self):
        engine, _, _ = run(V33)
        engine.commit(2)
        state = json.loads(json.dumps(engine.state_dict(), allow_nan=False))
        self.assertEqual(state['schema'], 'gradus-webshop-r2-v33')
        core.CreditEngine(V33).load_state_dict(state)
        with self.assertRaises(ValueError):
            core.CreditEngine(V33).load_state_dict(dict(state, schema='gradus-webshop-r2-v32'))
        with self.assertRaises(ValueError):
            core.CreditEngine(V32).load_state_dict(state)


class TimeoutChargeTests(unittest.TestCase):
    def test_every_action_at_the_final_state_carries_the_timeout_in_full(self):
        _, raws, old = run(V32, stall)
        _, _, new = run(SITTING, stall)
        for step in range(3, 15):
            self.assertAlmostEqual(old['raw'][uid(raws, 1, step)], -RANK * DECAY ** (14 - step))
            self.assertAlmostEqual(new['raw'][uid(raws, 1, step)], -RANK)       # ready state: (4 - 4 - 1) / 5
        self.assertEqual(new['raw'][uid(raws, 1, 2)], old['raw'][uid(raws, 1, 2)])   # choosing red made progress
        self.assertGreater(new['raw'][uid(raws, 1, 2)], 0)
        self.assertEqual(new['diagnostics']['timeout_state_actions'], 11)
        _, raws, new = run(SITTING, lambda r: stall(r, 'offered'))
        self.assertTrue(all(abs(new['raw'][uid(raws, 1, step)] + 2 * RANK) < 1e-12 for step in range(2, 15)))

    def test_actions_before_the_final_state_keep_the_decay(self):
        _, raws, old = run(V32, retreat)
        _, _, new = run(SITTING, retreat)
        value = (1 - 4 - 1) / 5                                                # sat on the search page, rank one
        for step in range(3, 15):
            self.assertAlmostEqual(new['raw'][uid(raws, 1, step)], value)
            self.assertAlmostEqual(old['raw'][uid(raws, 1, step)], value * DECAY ** (14 - step))
        # Going back led there but was taken from another state: one decay step, as a consequence and not the decision.
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 2)] - old['raw'][uid(raws, 1, 2)], value * (DECAY - DECAY ** 12))
        self.assertEqual(new['raw'][uid(raws, 1, 1)], old['raw'][uid(raws, 1, 1)])   # opening the product: progress

    def test_a_purchase_is_untouched(self):
        _, raws, old = run(V32)
        _, _, new = run(SITTING)
        self.assertEqual((old['raw'], old['centered']), (new['raw'], new['centered']))

    def test_buying_is_no_longer_worse_than_sitting_at_the_same_state(self):
        def mutate(raws):
            stall(raws, 'offered')
        _, raws, old = run(V32, mutate)
        _, _, new = run(SITTING, mutate)
        buys = [uid(raws, i, 2) for i in (0, 2, 4, 6)]                         # bought with red offered, not chosen
        sitting = [uid(raws, 1, step) for step in range(2, 13)]                # the same state, long before the horizon
        # v3.2: the early purchase is blamed and sitting there costs next to nothing.
        self.assertTrue(all(old['centered'][b] < old['centered'][s] for b in buys for s in sitting))
        self.assertTrue(all(new['centered'][b] >= new['centered'][s] for b in buys for s in sitting))
        self.assertTrue(all(new['centered'][s] < 0 for s in sitting))


class EpisodeTermTests(unittest.TestCase):
    def test_endings_are_ordered_and_the_term_sums_to_zero_over_the_group(self):
        _, raws, new = run(EPISODE, stall)
        part = new['episode']
        per_trajectory = [{part[s['action_uid']] for s in r['steps']} for r in raws]
        self.assertTrue(all(len(values) == 1 for values in per_trajectory))    # one value for the whole trajectory
        timeout, early, ready = (next(iter(per_trajectory[i])) for i in (1, 0, 3))
        self.assertLess(timeout, early)
        self.assertLess(early, ready)
        self.assertAlmostEqual(sum(part.values()), 0.0)
        self.assertEqual((new['diagnostics']['episode_groups'], new['diagnostics']['episode_purchases'],
                          new['diagnostics']['episode_timeouts']), (1, 7, 1))

    def test_no_purchase_ranks_below_every_purchase_whatever_state_it_reached(self):
        # Trajectory 1 reached the ready state and sat there; the even ones bought two states earlier.
        _, raws, new = run(EPISODE, stall)
        self.assertLess(new['episode'][uid(raws, 1, 0)], new['episode'][uid(raws, 0, 0)])
        self.assertAlmostEqual(new['episode'][uid(raws, 3, 0)] - new['episode'][uid(raws, 1, 0)],
                               new['episode'][uid(raws, 3, 0)] - new['episode'][uid(raws, 0, 0)]
                               + new['episode'][uid(raws, 0, 0)] - new['episode'][uid(raws, 1, 0)])

    def test_the_term_is_added_to_valid_actions_and_never_credits_a_noop_or_an_invalid_response(self):
        def mutate(raws):
            stall(raws)
            raws[5]['steps'][1]['format_valid'] = False                        # opens the product, malformed response
        _, raws, base = run(V32, mutate)
        _, _, new = run(EPISODE, mutate)
        search = uid(raws, 3, 0)
        self.assertGreater(new['episode'][search], 0)
        self.assertAlmostEqual(new['centered'][search], base['centered'][search] + new['episode'][search])
        repeated, malformed = uid(raws, 3, 3), uid(raws, 5, 1)
        self.assertGreater(new['episode'][repeated], 0)
        self.assertLessEqual(new['centered'][repeated], 0)
        self.assertEqual(new['centered'][malformed], 0.0)
        self.assertGreater(new['format_as_if_valid'][malformed], 0)
        self.assertGreater(new['diagnostics']['episode_capped_actions'], 0)
        # In the trajectory that ended worst nothing is capped: every action carries the negative term.
        self.assertTrue(all(new['centered'][s['action_uid']] <= base['centered'][s['action_uid']] + new['episode'][s['action_uid']] + 1e-12
                            for s in raws[1]['steps']))
        self.assertTrue(all(new['centered'][s['action_uid']] < 0 for s in raws[1]['steps'][3:]))

    def test_identical_endings_get_no_term(self):
        _, _, same = run(EPISODE, long=lambda i: False)                        # all eight buy from the same state
        self.assertEqual((same['episode'], same['diagnostics']['episode_groups']), ({}, 0))
        _, _, control = run(replace(EPISODE, control='coverage_only'), stall)
        self.assertEqual(control['episode'], {})

    def test_without_donors_the_comparison_is_bought_or_not(self):
        _, raws, blind = run(EPISODE, stall, with_donors=False)                # no success yet: no rank table
        part = blind['episode']
        self.assertEqual((blind['diagnostics']['episode_purchases'], blind['diagnostics']['episode_timeouts']), (7, 1))
        bought = {round(part[uid(raws, i, 0)], 12) for i in range(8) if i != 1}
        self.assertEqual(len(bought), 1)                                       # nothing ranks the purchases yet
        self.assertLess(part[uid(raws, 1, 0)], min(bought))
        self.assertAlmostEqual(sum(part.values()), 0.0)
        self.assertTrue(all(blind['raw'][uid(raws, i, len(raws[i]['steps']) - 1)] == 0 for i in range(8)))   # no step-level ending

    def test_mixed_groups_stay_untouched(self):
        engine = core.CreditEngine(V33)
        result = engine.prepare(donors(1), 1)
        self.assertEqual(result['episode'], {})
        self.assertTrue(all(v == 0 for v in result['centered'].values()))

    def test_position_variant_ranks_no_purchase_by_the_state_it_stopped_in(self):
        # Not adopted: on real traces it put buying below staying again (files *_position.json).
        _, raws, flat = run(EPISODE, stall)
        _, _, placed = run(replace(EPISODE, episode_credit='position'), stall)
        gap = lambda r: r['episode'][uid(raws, 0, 0)] - r['episode'][uid(raws, 1, 0)]   # early purchase minus the sitter
        self.assertGreater(gap(flat), 0)
        self.assertLess(gap(placed), gap(flat))          # the sitter had reached the ready state, two ranks further on
        self.assertAlmostEqual(sum(placed['episode'].values()), 0.0)

    def test_weight_scales_the_term(self):
        _, raws, one = run(EPISODE, stall)
        _, _, half = run(replace(EPISODE, episode_weight=0.5), stall)
        self.assertTrue(all(abs(half['episode'][u] - 0.5 * v) < 1e-12 for u, v in one['episode'].items()))


def delay(raws):
    """Trajectory 2 clicks something that is not on the page, then buys from the same state as before."""
    steps = raws[2]['steps']
    idle = dict(steps[2], action='click[green]', observation_after=fixtures.ITEM, environment_done=False, won=False)
    steps[2:] = [idle, dict(steps[2], step_id=3, action_uid='2:2:3')]


class NotAdoptedEndingTests(unittest.TestCase):
    def test_values_of_the_three_endings(self):
        _, raws, old = run(V32, stall)
        _, _, new = run(ENDING, stall)
        early, ready, sat = uid(raws, 0, 2), uid(raws, 3, 4), uid(raws, 1, 14)
        self.assertAlmostEqual(old['raw'][early], -RANK)
        self.assertEqual(new['raw'][early], 0.0)                               # worth what doing nothing there is worth
        self.assertAlmostEqual(new['raw'][ready], RANK)
        self.assertAlmostEqual(new['raw'][sat], -RANK)
        _, raws, new = run(ENDING, lambda r: stall(r, 'offered'))
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 14)], -RANK)            # one rank at any state (v3.2: two here)
        self.assertEqual((new['diagnostics']['terminal_ready_buys'], new['diagnostics']['terminal_premature_buys'],
                          new['diagnostics']['terminal_timeouts']), (3, 4, 1))

    def test_an_early_purchase_is_never_worse_off_than_a_noop_at_the_same_state(self):
        _, raws, old = run(V32, delay)
        _, _, new = run(FORGIVING, delay)
        buy, noop = uid(raws, 0, 2), uid(raws, 2, 2)
        self.assertLess(old['centered'][buy], old['centered'][noop])           # v3.2: waiting was the better-paid choice
        self.assertGreaterEqual(new['centered'][buy], new['centered'][noop])
        self.assertLessEqual(new['centered'][noop], 0)


class CombinedTests(unittest.TestCase):
    def test_an_early_purchase_still_loses_to_choosing_the_option(self):
        _, raws, new = run(V33)
        choose, buy = new['centered'][uid(raws, 3, 2)], new['centered'][uid(raws, 0, 2)]
        self.assertGreater(choose, 0)
        self.assertLess(buy, 0)
        self.assertLess(total(new, raws, 0), total(new, raws, 3))

    def mutate(self, raws):
        stall(raws, 'offered')            # trajectory 1 sits on the item page with red offered and never buys
        stall(raws, 'chosen', 5)          # trajectory 5 chooses red, then sits at the ready state

    def test_order_of_whole_trajectories(self):
        _, raws, new = run(V33, self.mutate)
        sat_early, sat_ready, bought_early, bought_ready = (total(new, raws, i) for i in (1, 5, 0, 3))
        self.assertLess(sat_early, bought_early)
        self.assertLess(sat_ready, bought_ready)
        self.assertLess(bought_early, bought_ready)

    def test_order_of_actions_at_the_state_with_red_offered(self):
        _, raws, new = run(V33, self.mutate)
        choose, buy = new['centered'][uid(raws, 3, 2)], new['centered'][uid(raws, 0, 2)]
        sit = [new['centered'][uid(raws, 1, step)] for step in range(2, 15)]
        self.assertGreater(choose, buy)
        self.assertTrue(all(buy > s for s in sit))
        self.assertTrue(all(s < 0 for s in sit))

    def test_buying_at_the_ready_state_beats_sitting_there(self):
        _, raws, new = run(V33, self.mutate)
        buy = new['centered'][uid(raws, 3, 4)]
        self.assertGreater(buy, 0)
        self.assertTrue(all(new['centered'][uid(raws, 5, step)] < 0 for step in range(3, 15)))

    def test_nothing_is_gated_and_no_noop_or_invalid_response_gets_a_positive_injection(self):
        def mutate(raws):
            self.mutate(raws)
            for i in range(8):
                for step in raws[i]['steps'][i % 3::2]:
                    step['format_valid'] = False
        _, raws, new = run(V33, mutate)
        self.assertEqual(new['gate_reasons'], {})
        uids = list(new['centered'])
        injection, _ = core.token_injections(new, uids, [i % 5 + 1 for i in range(len(uids))], V33)
        one_sided = new['one_sided'] | new['one_sided_format']
        self.assertTrue(all(v <= 0 for u, v in zip(uids, injection) if u in one_sided))
        self.assertTrue(any(v > 0 for v in injection))
        self.assertTrue(all(new['format_as_if_valid'][u] >= new['centered'][u] for u in new['one_sided_format']))

    def test_saved_engine_continues_identically(self):
        engine, _, _ = run(V33, self.mutate)
        engine.commit(2)
        resumed = core.CreditEngine(V33)
        resumed.load_state_dict(json.loads(json.dumps(engine.state_dict(), allow_nan=False)))
        raws = failures(3, self.mutate)
        a, b = engine.prepare(copy.deepcopy(raws), 3), resumed.prepare(copy.deepcopy(raws), 3)
        self.assertEqual((a['raw'], a['centered'], a['episode']), (b['raw'], b['centered'], b['episode']))


if __name__ == '__main__':
    outcome = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    sys.exit(not outcome.wasSuccessful())
