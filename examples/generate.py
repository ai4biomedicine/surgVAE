"""Regenerate the toy CSVs from the repository root with python -m examples.generate."""

import csv
import random
from pathlib import Path

from schema import FEATURES, OUTCOMES, STRUCTURED


def generate(directory, seed=2025):
    """Make independent, invented inputs and labels without reading any data."""
    rng = random.Random(seed)
    n = 12
    rows = []
    for _ in range(n):
        # These numbers illustrate column types, not a clinical distribution.
        row = {key: 0 for key in FEATURES}
        for name in STRUCTURED[7:49]:
            row[name] = int(rng.random() < 0.15)
        row.update(
            {
                "age": rng.randint(30, 80),
                "Sex": rng.randrange(2),
                "WEIGHT_IN_KG": rng.randint(50, 110),
                "HEIGHT_IN_INCHES": rng.randint(60, 76),
                "ASA": rng.randint(1, 4),
                "Pulse": rng.randint(55, 95),
                "SBP": rng.randint(100, 150),
                "DBP": rng.randint(60, 90),
                "SpO2": rng.randint(95, 100),
                "Temp": round(rng.uniform(36, 38), 1),
            }
        )
        # Sparse placeholders for the 500 procedure-text features.
        for index in rng.sample(range(500), 5):
            row[str(index)] = 1
        rows.append(row)

    # Give every head both classes so the metrics code can be exercised.
    positives = {name: rng.sample(range(n), 3) for name in OUTCOMES}
    labels = [{name: int(i in positives[name]) for name in OUTCOMES} for i in range(n)]
    for filename, columns, data in (
        ("inputs.csv", FEATURES, rows),
        ("outcomes.csv", OUTCOMES, labels),
    ):
        with (directory / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    generate(Path(__file__).parent)
