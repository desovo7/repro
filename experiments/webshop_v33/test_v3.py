"""CPU tests for the v3 changes: corrected instruction parser and pass-through propagation at gated actions.

Run: python3 -I test_v3.py   (also runs the inherited fixture, aligned and intervention suites against this package)
"""
import copy
from dataclasses import replace
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / 'webshop'
spec = importlib.util.spec_from_file_location('v3_ws', PACKAGE / '__init__.py', submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
sys.modules['v3_ws'] = module
spec.loader.exec_module(module)
core = importlib.import_module('v3_ws.core')
adapter = importlib.import_module('v3_ws.adapter')
credit = importlib.import_module('v3_ws.r2_credit')
fixtures = importlib.import_module('v3_ws.test_webshop')
aligned_tests = importlib.import_module('v3_ws.test_r2_aligned')

V3 = core.Config(gate_invalid_noop=True, instruction_parser='v2', gate_propagation='pass')
CUT = replace(V3, gate_propagation='cut')

# Real WebShop instruction shapes. The first is copied from the fixed panel; the others follow the same template.
PANEL = ('Find me home office furniture sets for dining room, living room with color: blue, and item shape: round, '
         'and size: 7 ft 8 in, and price lower than 60.00 dollars')
SLEEVE = "i am looking for men's t-shirts, long sleeve with color: black, and size: large, and price lower than 40.00 dollars"
VALUE_WITH = 'i want a mug with color: black with white dots, and size: 12 oz, and price lower than 20.00 dollars'
PLAIN = 'i need a gluten free snack bar, and price lower than 30.00 dollars'


class ParserTests(unittest.TestCase):
    def test_v2_keys_the_option_category_not_the_phrase_before_with(self):
        slots, limit, skeleton, conflicts = adapter.instruction_slots(PANEL, 'v2')
        self.assertEqual(slots, {'color': 'blue', 'item shape': 'round', 'size': '7 ft 8 in'})
        self.assertEqual((limit, conflicts), (60.0, set()))
        self.assertEqual(skeleton, '[["color","item shape","size"],true]')
        self.assertEqual(adapter.instruction_slots(SLEEVE, 'v2')[0], {'color': 'black', 'size': 'large'})

    def test_v1_is_unchanged_and_documents_the_defect(self):
        self.assertEqual(adapter.instruction_slots(PANEL), adapter.instruction_slots(PANEL, 'v1'))
        self.assertIn('living room with color', adapter.instruction_slots(PANEL)[0])
        self.assertNotIn('color', adapter.instruction_slots(PANEL)[0])
        self.assertEqual(sorted(adapter.instruction_slots(SLEEVE)[0]), ['long sleeve with color', 'size'])

    def test_v2_keeps_with_inside_a_value_and_handles_no_options(self):
        self.assertEqual(adapter.instruction_slots(VALUE_WITH, 'v2')[0], {'color': 'black with white dots', 'size': '12 oz'})
        self.assertEqual(adapter.instruction_slots(PLAIN, 'v2')[:2], ({}, 30.0))
        simple = 'I want a cotton shirt with color: red, and price lower than 30.00 dollars'
        self.assertEqual(adapter.instruction_slots(simple, 'v1'), adapter.instruction_slots(simple, 'v2'))

    def test_unknown_modes_are_rejected(self):
        with self.assertRaises(ValueError):
            adapter.instruction_slots(PANEL, 'v3')
        with self.assertRaises(ValueError):
            core.Config(instruction_parser='v3')
        with self.assertRaises(ValueError):
            core.Config(gate_propagation='leak')
        self.assertEqual((core.Config().instruction_parser, core.Config().gate_propagation), ('v1', 'cut'))

    def test_state_tracks_the_requested_option_only_under_v2(self):
        raw = fixtures.fixture(long=True)
        raw['instruction'] = 'I want a cotton shirt, long sleeve with color: red, and price lower than 30.00 dollars'
        v1 = core.parse_trace(copy.deepcopy(raw), core.Config())['states']
        v2 = core.parse_trace(copy.deepcopy(raw), core.Config(instruction_parser='v2'))['states']
        self.assertTrue(all('available_unselected' not in s and 'selected_requested' not in s for s in v1))
        self.assertIn('available_unselected', v2[2])   # item page, red offered, not yet chosen
        self.assertIn('selected_requested', v2[3])     # after click[red]


class PropagationTests(unittest.TestCase):
    def run_credit(self, cfg):
        raws = fixtures.batch()
        for r in raws[:4]:
            r['steps'][1]['format_valid'] = False      # the "open product" step, executed but format-invalid
        traces = [core.parse_trace(r, cfg)['trace'] for r in raws]

        def potential(t, _tables, _cfg):
            return [0., .2, .6] + [.6] * (len(t.steps) - 2), 0
        with patch.object(credit, 'potentials', potential):
            result = credit.credit(traces, [], cfg, cfg, 8, 15)
        first = [t.steps[0]['action_uid'] for t in traces]
        opened = [t.steps[1]['action_uid'] for t in traces]
        return result, first, opened

    def test_cut_makes_the_first_action_depend_on_the_next_gate(self):
        result, first, _ = self.run_credit(CUT)
        gated_next = {round(result['raw'][u], 9) for u in first[:4]}
        valid_next = {round(result['raw'][u], 9) for u in first[4:]}
        self.assertEqual(gated_next, {0.2})
        self.assertEqual(valid_next, {round(0.2 + 0.98 * 0.5 * 0.4, 9)})
        self.assertTrue(any(result['centered'][u] != 0 for u in first))

    def test_pass_removes_that_dependence_and_still_gates_the_action(self):
        result, first, opened = self.run_credit(V3)
        self.assertEqual({round(result['raw'][u], 9) for u in first}, {round(0.2 + 0.98 * 0.5 * 0.4, 9)})
        self.assertTrue(all(result['centered'][u] == 0 for u in first))
        for uid in opened[:4]:
            self.assertEqual([result[k][uid] for k in ('raw', 'deltas', 'centered')], [0., 0., 0.])
            self.assertIn('format_invalid', result['gate_reasons'][uid])
        uids = list(result['centered'])
        result['action_groups'] = {u: 'group' for u in uids}
        injection, _ = core.token_injections(result, uids, [i % 5 + 1 for i in range(len(uids))], V3)
        self.assertTrue(all(v == 0 for u, v in zip(uids, injection) if u in result['gate_reasons']))

    def test_pass_is_inert_without_gates(self):
        raws = fixtures.batch()
        a = core.CreditEngine(core.Config()).prepare(copy.deepcopy(raws), 1)
        b = core.CreditEngine(core.Config(gate_propagation='pass')).prepare(copy.deepcopy(raws), 1)
        self.assertEqual((a['raw'], a['centered']), (b['raw'], b['centered']))


class AbstractionAndCommitTests(unittest.TestCase):
    def test_count_abstraction_shares_tables_across_role_names(self):
        a = fixtures.fixture(long=True)
        b = fixtures.fixture(long=True)
        b['instruction'] = 'I want a cotton shirt with size: red, and price lower than 30.00 dollars'
        role = core.Config(instruction_parser='v2')
        count = core.Config(instruction_parser='v2', state_abstraction='count')
        self.assertNotEqual(core.parse_trace(a, role)['trace'].skeleton, core.parse_trace(b, role)['trace'].skeleton)
        self.assertEqual(core.parse_trace(a, count)['trace'].skeleton, core.parse_trace(b, count)['trace'].skeleton)
        self.assertEqual(core.parse_trace(a, count)['trace'].skeleton, '[1,true]')
        # One requested role: sorting cannot change the state keys.
        self.assertEqual(core.parse_trace(a, role)['states'], core.parse_trace(a, count)['states'])

    def commit_result(self, cfg):
        traces = [core.parse_trace(r, cfg)['trace'] for r in fixtures.batch()]

        def potential(t, _tables, _cfg):
            # Long trajectories buy from a higher stage (0.9) than short ones (0.6).
            return [0., .2, .6] + ([.6, .9, .9] if len(t.steps) == 5 else [.6]), 0
        with patch.object(credit, 'potentials', potential):
            return traces, credit.credit(traces, [], cfg, cfg, 8, 15)

    def test_commit_term_ranks_purchases_by_the_stage_bought_from(self):
        traces, base = self.commit_result(V3)
        _, both = self.commit_result(replace(V3, commit_bucket=True))
        self.assertEqual((base['diagnostics']['commit_buckets'], both['diagnostics']['commit_buckets']), (0, 1))
        term = {len(t.steps): both['centered'][t.steps[-1]['action_uid']] - base['centered'][t.steps[-1]['action_uid']]
                for t in traces}
        self.assertAlmostEqual(term[5], 0.15)    # bought from stage 0.9, group mean 0.75
        self.assertAlmostEqual(term[3], -0.15)   # bought from stage 0.6

    def test_commit_term_adds_to_the_state_anchor_and_leaves_other_actions_alone(self):
        traces, base = self.commit_result(V3)
        _, both = self.commit_result(replace(V3, commit_bucket=True))
        buys = {t.steps[-1]['action_uid'] for t in traces}
        self.assertEqual(base['raw'], both['raw'])
        for uid in base['centered']:
            if uid not in buys:
                self.assertEqual(base['centered'][uid], both['centered'][uid])

    def test_gated_or_single_purchases_do_not_form_a_commit_bucket(self):
        cfg = replace(V3, commit_bucket=True)
        raws = fixtures.batch()
        for r in raws[1:]:
            r['steps'][-1]['format_valid'] = False
        traces = [core.parse_trace(r, cfg)['trace'] for r in raws]
        result = credit.credit(traces, [], cfg, cfg, 8, 15)
        self.assertEqual(result['diagnostics']['commit_buckets'], 0)
        for t in traces[1:]:
            uid = t.steps[-1]['action_uid']
            self.assertEqual((result['raw'][uid], result['centered'][uid]), (0., 0.))


if __name__ == '__main__':
    suite = unittest.TestSuite()
    for mod in [fixtures, aligned_tests, sys.modules[__name__]]:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod))
    outcome = unittest.TextTestRunner(verbosity=1).run(suite)
    sys.exit(not outcome.wasSuccessful())
