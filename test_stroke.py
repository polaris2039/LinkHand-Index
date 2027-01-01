import unittest

import kinematics as k
import stroke_check as sc


class StrokeTests(unittest.TestCase):
    def test_inverse_circle_branch(self):
        for i in range(901):
            angle = i/10
            self.assertAlmostEqual(sc.required_angle(sc.stroke(angle)), angle, places=7)
        with self.assertRaises(ValueError):
            sc.required_angle(100)

    def test_index_transmission_against_kinematics(self):
        actual = sc.minimum_angle(k.L1, k.AB, k.END)
        self.assertAlmostEqual(actual, min(p["transmission_deg"] for p in k.scan()), places=8)

    def test_all_four_limits(self):
        for name, length, ab, end, ref in sc.DIGITS:
            with self.subTest(digit=name):
                self.assertAlmostEqual(sc.minimum_angle(length, ab, end), ref, delta=.15)
                self.assertLess(sc.stroke(end), sc.REFERENCE)
        self.assertAlmostEqual(sc.required_angle(sc.REFERENCE), 80.067, delta=.001)
        with self.assertRaises(ValueError):
            k.inverse(sc.REFERENCE)  # diagnostic extrapolation must not widen normal limits

    def test_index_rounding(self):
        lo, hi = k.sensitivity()
        self.assertLess(lo, k.MAX_STROKE)
        self.assertLess(k.MAX_STROKE, hi)
        self.assertLess(hi, sc.REFERENCE)


if __name__ == '__main__':
    unittest.main()
