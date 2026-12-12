# AI Sensor Positioning — 2D Range Estimation

A Python sensor-positioning and signal-analysis prototype originally developed in 2024, refreshed in December 2026 for the portfolio. It explores how three sensor intensity traces can be used to estimate a target location within a circular region.

## Features

- Extracts the strongest intensity peak from each JSON sensor trace.
- Estimates a 2D target using range-circle trilateration, linear least squares and iterative distance-residual refinement.
- Checks signal strength, geometric consistency and estimation residuals before accepting a position.
- Produces structured JSON results and optional Matplotlib diagnostics showing the sensor geometry and intensity traces.
- Includes synthetic test data and automated regression tests.

## Technology

Python, NumPy, Matplotlib, JSON, argparse and unittest.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sensor_positioning.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Generate a report and visualization using the synthetic example:

```bash
mkdir -p output
python sensor_positioning.py examples/sensor1.json examples/sensor2.json examples/sensor3.json --plot output/diagnostic.png --json output/report.json
python -m unittest discover -s tests -v
```

The synthetic example represents a known target at (100, -120) and recovers that position to numerical precision.

## Measurement model

The three sensors are assumed to be located at 0, 120 and 240 degrees around a circle of radius 600. Each input contains an `x` array of ranges and a corresponding `y` array of intensities. The optional `a` field labels the sensor; other original metadata is preserved but not used.

The selected peak range must represent a calibrated straight-line distance from the sensor to the same target. All distances and the radius must use consistent units.

The solver first obtains a linear estimate, then refines it by minimizing the distance residuals. A candidate is accepted only if the signal threshold, consistency tolerance and detection-region checks pass. The default threshold (50) and tolerance (40 range units) are illustrative settings, adjustable with `--threshold` and `--tolerance`; the geometry radius is adjustable with `--radius`.

## Results and limitations

| Status | Meaning |
| --- | --- |
| detected | A geometrically consistent candidate lies inside the detection region. |
| weak_signal | At least one sensor peak is below the threshold. |
| inconsistent_ranges | The measured ranges do not agree sufficiently with the assumed geometry. |
| outside_circle | The fitted candidate lies outside the detection region. |

The original three JSON files are retained unchanged. Their peak ranges are too short to intersect under the default geometry, so the program reports `inconsistent_ranges` rather than presenting a misleading location. This does not establish that a real target is absent; actual sensor calibration and measurement semantics need to be verified.

This is a mathematical estimation prototype, not a trained machine-learning model or a hardware-validated localization system. Synthetic tests demonstrate the numerical behavior under the stated assumptions.
