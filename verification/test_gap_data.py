"""Release checks on the paired two-device study. No linear solver or Git calls."""
import csv
import json
import unittest
import zipfile

from .gap_model import DATA, DEVICES
from .gap_results import sha


def read_table(name):
    with (DATA/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


class PublishedGap(unittest.TestCase):
    def test_bank(self):
        record = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
        self.assertEqual(sha(DATA/'solves.zip'), record['files']['solves.zip'])
        with zipfile.ZipFile(DATA/'solves.zip') as z:
            self.assertEqual(sorted(z.namelist()), sorted(record['cases']))
        self.assertEqual(len(record['cases']), 179)
        for name, count in (('mac', 75), ('fitted', 57), ('rich_cost', 7), ('mode_cost', 14),
                            ('repeated', 24), ('beam', 32), ('gate_summary', 4)):
            self.assertEqual(len(read_table(name)), count)
        self.assertTrue(all(r['paired_mesh'] == '1' for r in read_table('rich_cost')))

    def test_paired_deltas_and_model_separation(self):
        pts = {(r['device'], r['method'], int(r['mesh']), r['scenario'], r['variant']): r
               for r in read_table('points') if r['level'] == '1'}
        gate = read_table('gate_summary')
        for d in DEVICES:
            advanced, = [r for r in read_table('screen') if r['device'] == d and r['advanced'] == 'True']
            self.assertEqual(advanced['screen_ok'], 'True')
            for k, m in [('mac', 18), ('fit', 4)]:
                for v in ('cad', 'new', 'fab'):
                    n, s = [pts[d, k, m, q, v] for q in ('N', 'S')]
                    self.assertEqual(n['key'], s['key'])
                    self.assertAlmostEqual(float(n['G'])-float(s['G']), float(s['D']), places=13)
                    if v == 'new':
                        self.assertEqual(advanced['key'], s['key'])
            for method, m, sign in [('mac', 36, -1), ('fit', 8, 1)]:
                a, b = [pts[d, method, m, 'N', v] for v in ('new', 'cad')]
                self.assertGreater(sign*(float(a['F'])-float(b['F'])), 0)
            for r in gate:
                self.assertEqual(r['M50_nominal_pass'], 'True')
                self.assertEqual(r['M60_nominal_pass'], 'False')
        self.assertFalse(any(r['full_status'] != 'unresolved' for r in read_table('limit_joint')))

    def test_diagnostic_and_promotion_are_distinct(self):
        self.assertEqual(len(read_table('screen')), 8)
        rows = [r for r in read_table('prediction') if r['model'] == 'secant']
        self.assertEqual([sum(r['phase'] == v for r in rows)
                          for v in ('screen', 'confirm', 'extra_grid')], [16, 20, 10])
        self.assertFalse(any(r['advanced'] == 'False' and r['phase'] != 'screen' for r in rows))
        self.assertEqual(len(read_table('validation')), 136)
