#!/usr/bin/env python3
"""Flatten an existing component run's diagnostics, without reading chain draws."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "aggregate/run_summary.json").read_text())
    if run["status"] != "component_fit_completed":
        raise ValueError("A completed component fit is required")
    rows = []
    for name, value in run["diagnostics"].items():
        if isinstance(value, (list, dict)):
            continue
        rows.append({
            "metric": name, "value": value,
            "scope": "conditional_antibody_observation_component",
            "code_sha256": run["code_sha256"],
            "source_summary": "aggregate/run_summary.json",
        })
    target = args.run_dir / "aggregate/component_run_diagnostics.csv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} diagnostic metrics: {target}")


if __name__ == "__main__":
    main()
