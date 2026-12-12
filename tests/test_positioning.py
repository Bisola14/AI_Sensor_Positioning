import math
import unittest
from pathlib import Path
import numpy as np
from sensor_positioning import analyze, find_peak, load_sensor_data, estimate_position

ROOT = Path(__file__).resolve().parents[1]


def synthetic(target, radius=600):
    return [{"a": f"sensor{i+1}", "x": [d-1, d, d+1], "y": [60, 100, 70]}
            for i, angle in enumerate([0, 2*math.pi/3, 4*math.pi/3])
            for d in [math.hypot(target[0]-radius*math.cos(angle), target[1]-radius*math.sin(angle))]]


class PositionTests(unittest.TestCase):
    def test_peak(self):
        self.assertEqual(find_peak({"x":[1,2,3],"y":[4,8,6]}),2)

    def test_known_target(self):
        report = analyze(synthetic((100, -120)), tolerance=1)
        self.assertEqual(report["status"], "detected")
        np.testing.assert_allclose(report["position"], [100,-120], atol=1e-7)

    def test_center(self):
        np.testing.assert_allclose(estimate_position(synthetic((0,0))), [0,0], atol=1e-7)

    def test_weak_signal(self):
        data = synthetic((100,100))
        data[1]["y"] = [1,2,3]
        self.assertEqual(analyze(data)["status"], "weak_signal")

    def test_original_data_is_inconsistent(self):
        data = load_sensor_data([ROOT / f"sensor{i}.json" for i in range(1,4)])
        result = analyze(data)
        self.assertEqual(result["status"], "inconsistent_ranges")
        self.assertIsNone(result["position"])

    def test_outside_circle(self):
        self.assertEqual(analyze(synthetic((800,100)), tolerance=1)["status"], "outside_circle")

    def test_invalid_data(self):
        for bad in ({"x":[1,2],"y":[1]}, {"x":[1],"y":[float("nan")]}, {"x":[-1],"y":[3]}):
            with self.assertRaises(ValueError): find_peak(bad)
        with self.assertRaises(ValueError): analyze([])
        with self.assertRaises(ValueError): analyze(synthetic((0,0)), radius=-1)

if __name__ == "__main__":
    unittest.main()
