import unittest
import math
from experiment import trial, CASES
from kinematics import inverse


class Contact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {name:trial(name) for name in CASES}

    def test_free_trajectory(self):
        rows, metrics = self.samples['free']
        self.assertIsNone(metrics['first_contact_s'])
        self.assertAlmostEqual(rows[200]['stroke_mm'],4,delta=.01)
        for r in rows:
            if 0<=r['stroke_mm']<=4:
                p = inverse(r['stroke_mm'])
                self.assertLess(math.hypot(p['tip_y_mm']-r['tip_y_mm'], p['tip_z_mm']-r['tip_z_mm']),.01)

    def test_geometry(self):
        for rows, summary in self.samples.values():
            self.assertLess(summary['peak_link_residual_mm'], .01)
            self.assertLess(abs(rows[-1]['stroke_mm']), .01)
            self.assertEqual(len(rows),481)

    def test_obstacle(self):
        row = self.samples['block'][0][200]
        self.assertEqual(row['contact'],1)
        self.assertAlmostEqual(row['tip_y_mm'] - 4, -50, delta=.01)
        self.assertAlmostEqual(row['drive_N'],5.,delta=.01)

    def test_latch(self):
        a,sa=self.samples['block']
        b,sb=self.samples['hold']
        self.assertEqual(sa['first_contact_s'],sb['first_contact_s'])
        self.assertTrue(.4<sa['first_contact_s']<.5)
        self.assertAlmostEqual(a[200]['stroke_mm'],b[200]['stroke_mm'],delta=.01)
        self.assertLess(abs(b[200]['drive_N']),.01)
        self.assertLess(b[200]['command_mm'],2.1)
        self.assertEqual(b[200]['goal_mm'],4)

    def test_halving_step(self):
        for case,(_,coarse) in self.samples.items():
            _,fine = trial(case,.00005)
            self.assertAlmostEqual(fine['stroke_at_1s_mm'],coarse['stroke_at_1s_mm'],delta=.001)
            if case!='free':
                self.assertAlmostEqual(fine['first_contact_s'],coarse['first_contact_s'],delta=.0002)
