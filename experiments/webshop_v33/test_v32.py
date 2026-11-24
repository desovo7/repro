"""CPU tests for the v3.2 change: a format-invalid response is valued like a valid one and can only be blamed.

Run: python3 -I test_v32.py   (the inherited suites are test_v31.py, test_v3.py and test_intervention.py, unchanged)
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
spec = importlib.util.spec_from_file_location('v32_ws', PACKAGE / '__init__.py', submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
sys.modules['v32_ws'] = module
spec.loader.exec_module(module)
core = importlib.import_module('v32_ws.core')
fixtures = importlib.import_module('v32_ws.test_webshop')

V31 = core.Config(gate_invalid_noop=True, instruction_parser='v2', gate_propagation='pass', commit_bucket=True,
                  terminal_delta='outcome', noop_credit='negative', praise='progress')
V32 = replace(V31, format_credit='negative')
RANK = 1 / 5   # donors below rank four states: home, results, item with red offered, item with red chosen


def donors(iteration=1):
    return [fixtures.fixture(str(i), True, True, iteration) for i in range(8)]


def failures(iteration=2, mutate=None):
    """Odd trajectories choose red, click it again and buy; even ones buy without choosing."""
    raws = [fixtures.fixture(str(i), False, bool(i % 2), iteration) for i in range(8)]
    for r in raws:
        r['group_uid'] = 'failed'
    if mutate:
        mutate(raws)
    return raws


def run(cfg, mutate=None):
    engine = core.CreditEngine(cfg)
    engine.prepare(donors(1), 1)
    engine.commit(1)
    raws = failures(2, mutate)
    return engine, raws, engine.prepare(copy.deepcopy(raws), 2)


def uid(raws, trajectory, step):
    return raws[trajectory]['steps'][step]['action_uid']


def invalid(trajectory, step):
    def mutate(raws):
        raws[trajectory]['steps'][step]['format_valid'] = False
    return mutate


def stall(raws):
    """Trajectory 1 never buys: after choosing red it repeats the click until the horizon."""
    template = dict(raws[1]['steps'][2], action='click[red]', observation_before=fixtures.ITEM,
                    observation_after=fixtures.ITEM, environment_done=False, won=False)
    raws[1]['steps'] = raws[1]['steps'][:3] + [dict(template, step_id=i, action_uid=f'2:1:{i}') for i in range(3, 15)]


class ConfigTests(unittest.TestCase):
    def test_default_is_the_v31_gate_and_the_switch_needs_one_sided_noops(self):
        self.assertEqual(core.Config().format_credit, 'gated')
        with self.assertRaises(ValueError):
            core.Config(gate_invalid_noop=True, noop_credit='negative', format_credit='positive')
        with self.assertRaises(ValueError):
            core.Config(gate_invalid_noop=True, format_credit='negative')   # an invalid no-op would have no rule
        with self.assertRaises(ValueError):
            core.Config(format_credit='negative')

    def test_without_invalid_actions_the_switch_changes_nothing(self):
        _, _, old = run(V31)
        _, _, new = run(V32)
        self.assertEqual((old['raw'], old['centered'], old['gate_reasons']), (new['raw'], new['centered'], new['gate_reasons']))
        self.assertEqual(new['diagnostics']['one_sided_format_actions'], 0)
        self.assertNotIn('one_sided_format', old)

    def test_a_v31_checkpoint_is_refused(self):
        engine, _, _ = run(V32)
        engine.commit(2)
        state = json.loads(json.dumps(engine.state_dict(), allow_nan=False))
        self.assertEqual(state['schema'], core.SCHEMA)   # the v3.2 file pinned its own name; this copy runs under v3.3
        core.CreditEngine(V32).load_state_dict(state)
        with self.assertRaises(ValueError):
            core.CreditEngine(V32).load_state_dict(dict(state, schema='gradus-webshop-r2-v31'))
        with self.assertRaises(ValueError):
            core.CreditEngine(V31).load_state_dict(state)                   # same schema, different switch


class FormatCreditTests(unittest.TestCase):
    def test_format_never_shields_blame_and_never_earns_praise(self):
        """Flag each action invalid in turn: it gets min(credit as if valid, 0) and no other action moves."""
        _, raws, base = run(V31)                                            # every response valid
        checked = blamed = capped = 0
        for i in range(8):
            for step in range(len(raws[i]['steps'])):
                _, _, new = run(V32, invalid(i, step))
                u = uid(raws, i, step)
                self.assertNotIn(u, new['gate_reasons'])
                self.assertIn(u, new['one_sided_format'])
                self.assertEqual(new['raw'], base['raw'])
                self.assertEqual(new['centered'][u], min(base['centered'][u], 0.0))
                self.assertEqual(new['format_as_if_valid'][u], min(base['centered'][u], 0.0) if u in new['one_sided']
                                 else base['centered'][u])
                self.assertEqual({k: v for k, v in new['centered'].items() if k != u},
                                 {k: v for k, v in base['centered'].items() if k != u})
                checked, blamed, capped = checked + 1, blamed + (base['centered'][u] < 0), capped + (base['centered'][u] > 0)
        self.assertEqual(checked, 32)
        self.assertGreater(blamed, 0)
        self.assertGreater(capped, 0)

    def test_the_v31_gate_shielded_an_early_purchase_and_v32_does_not(self):
        early_buy = invalid(0, 2)                                           # buys with red offered but not chosen
        _, raws, old = run(V31, early_buy)
        _, _, new = run(V32, early_buy)
        u = uid(raws, 0, 2)
        self.assertEqual((old['gate_reasons'][u], old['raw'][u], old['centered'][u]), (['format_invalid'], 0.0, 0.0))
        self.assertAlmostEqual(new['raw'][u], -RANK)
        self.assertLess(new['centered'][u], 0)
        self.assertEqual(new['diagnostics']['auxiliary_excluded_format'], 0)
        self.assertEqual((new['diagnostics']['one_sided_format_actions'], new['diagnostics']['one_sided_format_negative'],
                          new['diagnostics']['one_sided_format_capped']), (1, 1, 0))

    def test_invalid_progress_keeps_its_value_for_peers_but_is_not_credited(self):
        _, raws, base = run(V31)
        _, _, new = run(V32, invalid(1, 2))                                 # chooses red: progress, raw value positive
        u = uid(raws, 1, 2)
        self.assertGreater(base['centered'][u], 0)
        self.assertEqual((new['raw'][u], new['centered'][u]), (base['raw'][u], 0.0))
        self.assertEqual(new['format_as_if_valid'][u], base['centered'][u])
        self.assertEqual(new['diagnostics']['one_sided_format_capped'], 1)
        self.assertEqual(new['centered'][uid(raws, 0, 2)], base['centered'][uid(raws, 0, 2)])   # peer at the same state

    def test_invalid_purchase_from_a_ready_state_is_compared_but_not_credited(self):
        _, raws, base = run(V31)
        _, _, new = run(V32, invalid(3, 4))
        u = uid(raws, 3, 4)
        self.assertGreater(base['centered'][u], 0)
        self.assertAlmostEqual(new['raw'][u], RANK)
        self.assertEqual(new['centered'][u], 0.0)
        self.assertEqual(new['diagnostics']['terminal_ready_buys'], base['diagnostics']['terminal_ready_buys'])

    def test_a_response_that_executes_nothing_is_a_one_sided_noop(self):
        def garbled(raws):
            raws[1]['steps'][3]['format_valid'] = False                     # no action block: the environment got text
            raws[1]['steps'][3]['action'] = 'd then i will buy it'
        _, raws, new = run(V32, garbled)
        u = uid(raws, 1, 3)
        self.assertNotIn(u, new['gate_reasons'])
        self.assertIn(u, new['one_sided'])
        self.assertIn(u, new['one_sided_format'])
        self.assertEqual(new['raw'][u], 0.0)
        self.assertLess(new['centered'][u], 0)                              # the peers bought from this ready state

    def test_invalid_actions_in_the_closing_run_carry_the_timeout(self):
        def mutate(raws):
            stall(raws)
            raws[1]['steps'][14]['format_valid'] = False
        _, raws, old = run(V31, mutate)
        _, _, new = run(V32, mutate)
        self.assertEqual(old['raw'][uid(raws, 1, 14)], 0.0)                 # v3.1: the last action escaped the charge
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 14)], -RANK)
        self.assertAlmostEqual(new['raw'][uid(raws, 1, 13)], -RANK * 0.98 * 0.5)
        self.assertLess(new['centered'][uid(raws, 1, 14)], 0)

    def test_no_invalid_action_receives_a_positive_injection(self):
        def mutate(raws):
            for i in range(8):
                for step in raws[i]['steps'][i % 3::2]:
                    step['format_valid'] = False
        _, raws, new = run(V32, mutate)
        self.assertEqual(new['gate_reasons'], {})
        uids = list(new['centered'])
        injection, _ = core.token_injections(new, uids, [i % 5 + 1 for i in range(len(uids))], V32)
        flagged = {s['action_uid'] for r in raws for s in r['steps'] if not s['format_valid']}
        self.assertEqual(flagged, new['one_sided_format'])
        self.assertTrue(all(v <= 0 for x, v in zip(uids, injection) if x in flagged))
        self.assertTrue(any(v < 0 for x, v in zip(uids, injection) if x in flagged))

    def test_mixed_groups_stay_untouched(self):
        engine = core.CreditEngine(V32)
        raws = donors(1)
        raws[0]['steps'][2]['format_valid'] = False
        result = engine.prepare(copy.deepcopy(raws), 1)
        self.assertEqual(result['one_sided_format'], set())
        self.assertTrue(all(v == 0 for v in result['centered'].values()))


if __name__ == '__main__':
    outcome = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    sys.exit(not outcome.wasSuccessful())
