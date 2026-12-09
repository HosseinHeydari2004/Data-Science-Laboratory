"""Generate deterministic, private-data-free examples for the workspace."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def frames():
    rng = np.random.default_rng(42)
    size = 240
    temperature = rng.normal(59, 7, size)
    pressure = rng.normal(3.2, 0.6, size)
    vibration = rng.normal(0.35, 0.12, size)
    load = rng.normal(71, 13, size)
    line = rng.choice(["North", "South", "West"], size)
    indicator = (
        (temperature - 59) / 7
        + (load - 71) / 13
        + 2.8 * (vibration - 0.35)
        + rng.normal(0, 0.8, size)
    )
    frame = pd.DataFrame(
        {
            "temperature_c": temperature.round(2),
            "pressure_bar": pressure.round(3),
            "vibration_mm_s": vibration.round(3),
            "load_pct": load.round(2),
            "line": line,
            "shift": rng.choice(["Morning", "Evening", "Night"], size),
            "maintenance_due": indicator > 0.25,
        }
    )
    frame.loc[rng.choice(size, 13, replace=False), "pressure_bar"] = np.nan
    frame = pd.concat([frame, frame.iloc[:3]], ignore_index=True)
    yield "sensor-maintenance.csv", frame
    yield (
        "sensor-severity.csv",
        frame.assign(
            severity=np.resize(np.digitize(indicator, [-0.7, 0.8]), len(frame))
        ).drop(columns="maintenance_due"),
    )
    yield (
        "sensor-efficiency.csv",
        frame.assign(
            efficiency=(90 - 0.24 * frame.load_pct + 0.36 * frame.temperature_c).round(
                2
            )
        ).drop(columns="maintenance_due"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in frames():
        frame.to_csv(args.output / name, index=False)


if __name__ == "__main__":
    main()
