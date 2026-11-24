"""CPU tests for the v3.1 changes: the value of a failed purchase, and one-sided credit for no-ops.

Run: python3 -I test_v31.py   (the inherited suites are test_v3.py and test_intervention.py, unchanged from v3)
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
spec = importlib.util.spec_from_file_location('v31_ws', PACKAGE / '__init__.py', submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
sys.modules['v31_ws'] = module
spec.loader.exec_module(module)
core = importlib.import_module('v31_ws.core')
credit = importlib.import_module('v31_ws.r2_credit')
fixtures = importlib.import_module('v31_ws.test_webshop')

V3 = core.Config(gate_invalid_noop=True, instruction_parser='v2', gate_propagation='pass', commit_bucket=True)
TERMINAL = replace(V3, terminal_delta='purchase')
ONE_SIDED = replace(V3, noop_credit='negative')
BOTH = replace(V3, terminal_delta='purchase', noop_credit='negative')
V31 = replace(V3, terminal_delta='outcome', noop_credit='negative', praise='progress')
RANK = 1 / 5   # donors below rank four states: home, results, item with red offered, item with red chosen


def donors(iteration=1, short_wins=0):
    """One mixed group: successes that choose red and then buy, plus `short_wins` that buy without choosing."""
    return [fixtures.fixture(str(i), True, i >= short_wins, iteration) for i in range(8)]


def failures(iteration=2, mutate=None):
    raws = [fixtures.fixture(str(i), False, bool(i % 2), iteration) for i in range(8)]
    for r in raws:
        r['group_uid'] = 'failed'
    if mutate:
        mutate(raws)
    return raws


def run(cfg, mutate=None, short_wins=0):
    engine = core.CreditEngine(cfg)
    engine.prepare(donors(1, short_wins), 1)
    engine.commit(1)
    raws = failures(2, mutate)
    return engine, raws, engine.prepare(copy.deepcopy(raws), 2)


def uid(raws, trajectory, step):
    return raws[trajectory]['steps'][step]['action_uid']


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_v3_behaviour_and_unknown_modes_are_rejected(self):
        self.assertEqual((core.Config().terminal_delta, core.Config().noop_credit, core.Config().praise), ('none', 'gated', 'any'))
        with self.assertRaises(ValueError):
            core.Config(terminal_delta='forfeit')
        with self.assertRaises(ValueError):
            core.Config(praise='none')
        with self.assertRaises(ValueError):
            core.Config(gate_invalid_noop=True, noop_credit='positive')
        with self.assertRaises(ValueError):
            core.Config(noop_credit='negative')   # needs the gate it refines

    def test_switches_off_reproduce_v3_on_the_same_history(self):
        _, raws, base = run(V3)
        engine = core.CreditEngine(replace(V3, terminal_delta='none', noop_credit='gated', praise='any'))
        engine.prepare(donors(1), 1)
        engine.commit(1)
        again = engine.prepare(copy.deepcopy(raws), 2)
        self.assertEqual((base['raw'], base['centered'], base['gate_reasons']), (again['raw'], again['centered'], again['gate_reasons']))
        self.assertNotIn('terminal_ready_buys', base['diagnostics'])
        self.assertNotIn('one_sided', base)


class ReadyStateTests(unittest.TestCase):
    def test_the_state_successes_bought_from_is_recorded_and_survives_a_json_round_trip(self):
        engine = core.CreditEngine(V3)
        engine.prepare(donors(1), 1)
        engine.commit(1)
        buys = engine.history[0]['buys']
        self.assertEqual(len(buys), 1)
        (state, count), = next(iter(buys.values())).items()
        self.assertEqual((json.loads(state)[2], count), (['selected_requested'], 8))
        resumed = core.CreditEngine(V3)
        resumed.load_state_dict(json.loads(json.dumps(engine.state_dict(), allow_nan=False)))
        a, b = engine.prepare(failures(2), 2), resumed.prepare(failures(2), 2)
        self.assertEqual((a['raw'], a['centered']), (b['raw'], b['centered']))

    def test_a_state_is_ready_only_with_landmark_support(self):
        engine, _, _ = run(TERMINAL, short_wins=3)       # 5 of 8 successes buy after choosing, 3 without
        ready = engine.table_snapshot['ready']
        self.assertEqual([json.loads(s)[2] for states in ready.values() for s in states], [['selected_requested']])
        engine, _, _ = run(TERMINAL, short_wins=4)       # 4 and 4: both reach the support of max(3, half)
        self.assertEqual(sorted(json.loads(s)[2] for states in engine.table_snapshot['ready'].values() for s in states),
                         [['available_unselected'], ['selected_requested']])

    def test_history_saved_without_purchase_counts_still_merges(self):
        stats = credit.empty_stats()
        del stats['buys']
        merged = credit.merge_stats([stats, credit.empty_stats()])
        self.assertEqual(merged['buys'], {})
        self.assertEqual(credit.build_tables(merged, V3).ready, {})


class TerminalDeltaTests(unittest.TestCase):
    def test_purchase_is_valued_by_where_successes_buy(self):
        _, raws, base = run(V3)
        _, _, new = run(TERMINAL)
        for i in range(8):
            last = len(raws[i]['steps']) - 1
            self.assertEqual(base['raw'][uid(raws, i, last)], 0.0)
            # Long trajectories chose red first (ready state, one rank up); short ones bought one rank early.
            self.assertAlmostEqual(new['raw'][uid(raws, i, last)], RANK if i % 2 else -RANK)
        self.assertEqual((new['diagnostics']['terminal_ready_buys'], new['diagnostics']['terminal_premature_buys']), (4, 4))

    def test_the_value_stays_on_the_purchase(self):
        _, raws, base = run(V3)
        _, _, new = run(TERMINAL)
        for i in range(8):
            for step in range(len(raws[i]['steps']) - 1):
                self.assertEqual(base['raw'][uid(raws, i, step)], new['raw'][uid(raws, i, step)])

    def test_buying_early_is_blamed_against_choosing_the_option_at_the_same_state(self):
        _, raws, base = run(V3)
        _, _, new = run(TERMINAL)
        early_buy, choose = uid(raws, 0, 2), uid(raws, 1, 2)   # both taken from the item page with red offered
        self.assertLess(new['centered'][early_buy], base['centered'][early_buy])
        self.assertLess(new['centered'][early_buy], 0)
        self.assertGreater(new['centered'][choose], 0)
        self.assertGreater(new['centered'][choose] - new['centered'][early_buy],
                           base['centered'][choose] - base['centered'][early_buy])

    def test_gated_purchase_and_unranked_task_get_nothing(self):
        def invalid(raws):
            raws[0]['steps'][-1]['format_valid'] = False
        _, raws, new = run(TERMINAL, invalid)
        self.assertEqual((new['raw'][uid(raws, 0, 2)], new['centered'][uid(raws, 0, 2)]), (0.0, 0.0))
        engine = core.CreditEngine(TERMINAL)                   # no donors: no rank table for this task shape
        raws = failures(1)
        result = engine.prepare(copy.deepcopy(raws), 1)
        self.assertTrue(all(result['raw'][uid(raws, i, len(raws[i]['steps']) - 1)] == 0 for i in range(8)))
        self.assertEqual(result['diagnostics']['terminal_ready_buys'] + result['diagnostics']['terminal_premature_buys'], 0)

    def test_coverage_only_control_carries_no_purchase_value(self):
        _, raws, new = run(replace(TERMINAL, control='coverage_only'))
        self.assertTrue(all(new['raw'][uid(raws, i, len(raws[i]['steps']) - 1)] == 0 for i in range(8)))


class OneSidedNoopTests(unittest.TestCase):
    def test_valid_noop_leaves_the_gate_and_is_never_credited(self):
        _, raws, gated = run(V3)
        _, _, soft = run(ONE_SIDED)
        repeated = [uid(raws, i, 3) for i in (1, 3, 5, 7)]     # second click[red]: accepted, changes nothing
        for u in repeated:
            self.assertIn('semantic_noop', gated['gate_reasons'][u])
            self.assertNotIn(u, soft['gate_reasons'])
            self.assertIn(u, soft['one_sided'])
            self.assertEqual(soft['raw'][u], 0.0)
            self.assertLessEqual(soft['centered'][u], 0.0)
        self.assertEqual(soft['diagnostics']['one_sided_noop_actions'], 4)

    def test_noop_is_blamed_when_a_peer_at_the_same_state_did_better(self):
        _, raws, new = run(BOTH)
        for i in (1, 3, 5, 7):
            # Same state: the repeated click (0) and the purchase from a ready state (+one rank).
            self.assertAlmostEqual(new['centered'][uid(raws, i, 3)], -RANK / 2)
        self.assertEqual(new['diagnostics']['one_sided_noop_negative'], 4)

    def test_noop_is_not_praised_when_peers_did_worse(self):
        def stall(raws):
            raws[0]['steps'][2]['action'] = 'click[green]'     # not on the page: executed format, no effect
            raws[0]['steps'][2]['environment_done'] = False
            raws[0]['steps'][2]['observation_after'] = fixtures.ITEM
            for i in range(3, 15):
                raws[0]['steps'].append(dict(raws[0]['steps'][2], step_id=i, action_uid=f'2:0:{i}'))
        _, raws, new = run(BOTH, stall)
        stalled = [uid(raws, 0, i) for i in range(2, 15)]
        early_buys = [uid(raws, i, 2) for i in (2, 4, 6)]
        self.assertTrue(all(new['centered'][u] < 0 for u in early_buys))
        # The mean of that state's bucket is pulled below zero by the early purchases, yet the no-ops stay at zero.
        self.assertTrue(all(new['centered'][u] <= 0 for u in stalled))
        self.assertTrue(all(u in new['one_sided'] for u in stalled))

    def test_format_invalid_noop_stays_fully_gated(self):
        def invalid(raws):
            raws[1]['steps'][3]['format_valid'] = False
        _, raws, new = run(BOTH, invalid)
        u = uid(raws, 1, 3)
        self.assertEqual(sorted(new['gate_reasons'][u]), ['format_invalid', 'semantic_noop'])
        self.assertNotIn(u, new['one_sided'])
        self.assertEqual((new['raw'][u], new['centered'][u]), (0.0, 0.0))
        uids = list(new['centered'])
        injection, _ = core.token_injections(new, uids, [i % 5 + 1 for i in range(len(uids))], V31)
        self.assertTrue(all(v == 0 for x, v in zip(uids, injection) if x in new['gate_reasons']))

    def test_an_earlier_action_does_not_depend_on_a_later_noop(self):
        _, raws, new = run(BOTH)
        chose = {round(new['raw'][uid(raws, i, 2)], 9) for i in (1, 3, 5, 7)}
        self.assertEqual(chose, {round(RANK, 9)})


def stall(raws, state='chosen'):
    """Trajectory 1 never buys: after choosing red (or, with state='offered', right after opening) it repeats a click."""
    keep = 3 if state == 'chosen' else 2
    steps = raws[1]['steps'][:keep]
    action = 'click[red]' if state == 'chosen' else 'click[green]'
    template = dict(raws[1]['steps'][2], action=action, observation_before=fixtures.ITEM, observation_after=fixtures.ITEM,
                    environment_done=False, won=False)
    raws[1]['steps'] = steps + [dict(template, step_id=i, action_uid=f'2:1:{i}') for i in range(keep, 15)]


class TimeoutTests(unittest.TestCase):
    def test_timeout_is_one_rank_below_buying_from_the_same_state(self):
        _, raws, new = run(V31, stall)
        decay = 0.98 * 0.5
        for back, step in enumerate(range(14, 2, -1)):
            self.assertAlmostEqual(new['raw'][uid(raws, 1, step)], -RANK * decay ** back)   # ready state: (4 - 4 - 1) / 5
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 2)], RANK)     # choosing red made progress and is not charged
        self.assertEqual(new['diagnostics']['terminal_timeouts'], 1)
        _, raws, new = run(V31, lambda r: stall(r, 'offered'))
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 14)], -2 * RANK)   # red still not chosen: (3 - 4 - 1) / 5
        _, _, without = run(BOTH, lambda r: stall(r, 'offered'))
        self.assertEqual(new['raw'][uid(raws, 1, 1)], without['raw'][uid(raws, 1, 1)])   # opening the product keeps its value
        self.assertGreater(new['raw'][uid(raws, 1, 1)], 0)

    def test_stalling_at_a_ready_state_ranks_below_buying_there(self):
        _, raws, new = run(V31, stall)
        buy = new['centered'][uid(raws, 3, 4)]
        self.assertGreater(buy, 0)
        self.assertLess(new['centered'][uid(raws, 1, 14)], 0)
        self.assertLess(sum(new['centered'][uid(raws, 1, i)] for i in range(15)),
                        sum(new['centered'][uid(raws, 3, i)] for i in range(5)))

    def test_purchase_only_mode_leaves_timeouts_alone(self):
        _, raws, new = run(BOTH, stall)
        self.assertTrue(all(new['raw'][uid(raws, 1, i)] == 0 for i in range(3, 15)))
        self.assertEqual(new['diagnostics']['terminal_timeouts'], 0)

    def test_gated_actions_in_the_closing_run_get_nothing(self):
        def mutate(raws):
            stall(raws)
            raws[1]['steps'][14]['format_valid'] = False
        _, raws, new = run(V31, mutate)
        self.assertEqual((new['raw'][uid(raws, 1, 14)], new['centered'][uid(raws, 1, 14)]), (0.0, 0.0))
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 13)], -RANK * 0.98 * 0.5)


class PraiseTests(unittest.TestCase):
    def test_least_bad_action_is_not_rewarded(self):
        _, raws, loose = run(BOTH, lambda r: stall(r, 'offered'))
        _, _, strict = run(replace(BOTH, praise='progress'), lambda r: stall(r, 'offered'))
        for u, v in strict['centered'].items():
            if strict['raw'][u] <= 0:
                self.assertLessEqual(v, 0)
            else:
                self.assertEqual(v, loose['centered'][u])
        self.assertEqual(strict['diagnostics']['praise_capped_actions'],
                         sum(loose['raw'][u] <= 0 < v for u, v in loose['centered'].items()))

    def test_progress_is_still_rewarded_and_blame_is_untouched(self):
        _, raws, loose = run(BOTH)
        _, _, strict = run(replace(BOTH, praise='progress'))
        choose, early_buy = uid(raws, 1, 2), uid(raws, 0, 2)
        self.assertGreater(strict['centered'][choose], 0)
        self.assertEqual(strict['centered'][early_buy], loose['centered'][early_buy])
        self.assertLess(strict['centered'][early_buy], 0)


if __name__ == '__main__':
    outcome = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    sys.exit(not outcome.wasSuccessful())
