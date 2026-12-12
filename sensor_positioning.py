"""Estimate a 2-D target from three intensity-versus-range sensor traces."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def peak(data: dict) -> tuple[float, float]:
    """Return range and intensity at the strongest sample."""
    try:
        x = np.asarray(data["x"], dtype=float)
        y = np.asarray(data["y"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("A sensor requires numeric x (range) and y (intensity) arrays.") from exc
    if x.ndim != 1 or y.ndim != 1 or not len(x) or x.shape != y.shape:
        raise ValueError("Sensor arrays must be non-empty, one-dimensional and equal in length.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any() or (y < 0).any():
        raise ValueError("Sensor samples must be finite and non-negative.")
    index = int(np.argmax(y))
    return float(x[index]), float(y[index])


def find_peak(data: dict) -> float:
    """Compatibility helper: return the range at the intensity peak."""
    return peak(data)[0]


def load_sensor_data(filenames):
    return [json.loads(Path(filename).read_text(encoding="utf-8")) for filename in filenames]


def analyze(sensor_data, radius=600.0, min_intensity_threshold=50.0, tolerance=40.0):
    """Fit range circles and check whether the result is physically consistent.

    Sensors are positioned 120 degrees apart; distances must be calibrated
    straight-line ranges from each sensor to the same object.
    """
    if len(sensor_data) != 3:
        raise ValueError("Exactly three sensor traces are required, in angular order.")
    if not all(math.isfinite(v) for v in (radius, min_intensity_threshold, tolerance)) or radius <= 0 or min_intensity_threshold < 0 or tolerance < 0:
        raise ValueError("Radius must be positive; threshold and tolerance must be non-negative.")
    angles = np.deg2rad([0, 120, 240])
    anchors = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    readings = [peak(data) for data in sensor_data]
    ranges = np.array([r[0] for r in readings])
    intensities = np.array([r[1] for r in readings])
    result = {"status": "weak_signal", "position": None, "candidate": None,
              "residual_rmse": None, "pairwise_gap": None, "inside_circle": None,
              "radius": radius, "threshold": min_intensity_threshold, "tolerance": tolerance,
              "sensors": [{"name": str(data.get("a", f"sensor{i+1}")), "anchor": anchors[i].tolist(),
                           "peak_range": float(ranges[i]), "peak_intensity": float(intensities[i])}
                          for i, data in enumerate(sensor_data)]}
    if (intensities < min_intensity_threshold).any():
        return result

    # Subtract the first squared-distance equation from the other two.
    # This produces a linear least-squares seed for the range-circle fit.
    a = 2 * (anchors[1:] - anchors[0])
    b = ranges[0] ** 2 - ranges[1:] ** 2 + np.sum(anchors[1:] ** 2, axis=1) - np.sum(anchors[0] ** 2)
    position = np.linalg.lstsq(a, b, rcond=None)[0]

    # Refine using damped Gauss-Newton on distance residuals.
    for _ in range(25):
        delta = position - anchors
        predicted = np.linalg.norm(delta, axis=1)
        residual = predicted - ranges
        jacobian = delta / np.maximum(predicted[:, None], 1e-12)
        step = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
        if np.linalg.norm(step) < 1e-8:
            break
        old_cost = float(residual @ residual)
        scale = 1.0
        while scale >= 1/1024:
            candidate = position - scale * step
            error = np.linalg.norm(candidate - anchors, axis=1) - ranges
            if float(error @ error) < old_cost:
                position = candidate
                break
            scale *= 0.5
        else:
            break
    residual = np.linalg.norm(position - anchors, axis=1) - ranges
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    gap = max(0.0, *(max(float(np.linalg.norm(anchors[i]-anchors[j])) - ranges[i]-ranges[j],
                         abs(ranges[i]-ranges[j])-float(np.linalg.norm(anchors[i]-anchors[j])))
                      for i in range(3) for j in range(i+1,3)))
    inside = bool(np.linalg.norm(position) <= radius + 1e-8)
    result.update(candidate=position.tolist(), residual_rmse=rmse, pairwise_gap=float(gap), inside_circle=inside)
    if rmse > tolerance or gap > 2 * tolerance:
        result["status"] = "inconsistent_ranges"
    elif not inside:
        result["status"] = "outside_circle"
    else:
        result.update(status="detected", position=position.tolist())
    return result


def estimate_position(sensor_data, radius=600, min_intensity_threshold=50):
    """Return accepted coordinates, or (None, None) when detection fails."""
    result = analyze(sensor_data, radius, min_intensity_threshold)
    return tuple(result["position"]) if result["position"] is not None else (None, None)


def is_object_present(estimated_position, radius=600):
    return all(v is not None for v in estimated_position) and math.hypot(*estimated_position) <= radius


def plot_report(result, data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, (geometry, traces) = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    fig.suptitle("Three-sensor positioning | " + result["status"].replace("_", " ").title(), fontsize=15, fontweight="bold")
    radius = result["radius"]
    geometry.add_patch(Circle((0, 0), radius, fill=False, ls="--", color="#64748b", label="Detection region"))
    colors = ["#2563eb", "#d97706", "#059669"]
    for sensor, raw, color in zip(result["sensors"], data, colors):
        x, y = sensor["anchor"]
        geometry.scatter(x, y, marker="^", color=color, s=65, label=sensor["name"])
        geometry.add_patch(Circle((x, y), sensor["peak_range"], fill=False, color=color, alpha=.65))
        traces.plot(raw["x"], raw["y"], color=color, marker="o", label=sensor["name"])
        traces.scatter(sensor["peak_range"], sensor["peak_intensity"], color=color, s=70, edgecolors="black", zorder=3)
    if result["candidate"] is not None:
        geometry.scatter(*result["candidate"], marker="x", s=100, color="#111827",
                         label="Accepted estimate" if result["position"] else "Rejected candidate")
    geometry.set(title="Sensor geometry and range circles", xlabel="X (range units)", ylabel="Y (range units)", aspect="equal")
    geometry.autoscale_view()
    geometry.legend(fontsize=8, loc="best")
    geometry.grid(alpha=.2)
    traces.axhline(result["threshold"], ls="--", color="#64748b", label="Intensity threshold")
    traces.set(title="Intensity traces and selected peaks", xlabel="Range (input units)", ylabel="Intensity")
    traces.legend(fontsize=8)
    traces.grid(alpha=.2)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Three JSON traces, ordered at 0, 120, 240 degrees.")
    parser.add_argument("--radius", type=float, default=600)
    parser.add_argument("--threshold", type=float, default=50)
    parser.add_argument("--tolerance", type=float, default=40)
    parser.add_argument("--plot", type=Path, help="Save a diagnostic PNG.")
    parser.add_argument("--json", type=Path, help="Save the detailed JSON report.")
    args = parser.parse_args()
    try:
        data = load_sensor_data(args.files or [ROOT / f"sensor{i}.json" for i in range(1, 4)])
        result = analyze(data, args.radius, args.threshold, args.tolerance)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.json:
            args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.plot:
            plot_report(result, data, args.plot)
    except (ValueError, OSError, TypeError, np.linalg.LinAlgError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
