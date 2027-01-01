import unittest

from pinch import run, scene


class PinchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.low, cls.fail = run(25, .25)
        cls.high, cls.hold = run(25, .5)

    def test_free_box_and_friction(self):
        model = scene(25, .5, .0001)
        self.assertEqual(model.nq, 6 + 7)
        self.assertEqual(model.nu, 2)
        self.assertAlmostEqual(model.body('object').mass[0], .025)
        self.assertEqual(sorted(model.pair_dim), [3, 6, 6])
        self.assertEqual(sorted(model.pair_friction[:, 0]), [.5, .5, .6])

    def test_timing(self):
        self.assertEqual(len(self.low), 841)
        for history in [self.low, self.high]:
            self.assertEqual(history[0]['time_s'], 0)
            self.assertEqual(history[-1]['time_s'], 4.2)
            self.assertAlmostEqual(history[200]['tray_z_mm'] - history[260]['tray_z_mm'], 12)
            self.assertAlmostEqual(history[100]['q2'], history[100]['q5'], delta=.00001)
            self.assertAlmostEqual(history[50]['tray_N'], .025 * 9.81, delta=.002)

    def test_loaded_tray_disqualifies_grasp(self):
        self.assertEqual(self.fail['held'], 0)
        self.assertEqual(self.fail['tray_loaded'], 1)
        self.assertAlmostEqual(self.fail['max_drop_mm'], 12., delta=.05)
        self.assertGreater(self.low[460]['tray_N'], .01)

    def test_two_sided_contact_and_release(self):
        self.assertEqual(self.hold['held'], 1)
        self.assertEqual(self.hold['tray_loaded'], 0)
        self.assertGreater(self.hold['min_pad_N'], .01)
        self.assertLess(self.hold['max_drop_mm'], .05)
        self.assertLess(self.hold['sampled_residual_mm'], .01)
        self.assertAlmostEqual(self.high[-1]['drop_mm'], 12., delta=.05)
        self.assertAlmostEqual(self.high[-1]['tray_N'], .025 * 9.81, delta=.002)

    def test_smaller_step(self):
        for mu, original in ((.25, self.fail), (.5, self.hold)):
            _, fine = run(25, mu, .00005)
            self.assertEqual(original['held'], fine['held'])
            self.assertAlmostEqual(original['max_drop_mm'], fine['max_drop_mm'], delta=.02)


if __name__ == '__main__':
    unittest.main()
