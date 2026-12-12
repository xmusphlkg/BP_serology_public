#!/usr/bin/env python3
"""Adapt the ECDC seroincidence 2.0.0 model-4 joint parameter sample.

This is an independent implementation of the published two-phase trajectory:
exponential rise followed by power-law decay. Rows stay paired. Outputs describe
the source model's response distribution, not Chinese infections or calibrated
assay performance. The source parameter file stays outside the thesis repository.
ECDC source/model: https://www.ecdc.europa.eu/en/publications-data/seroincidence-calculator-tool
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
FIELDS = ("y1", "alpha", "yb", "r", "y0", "mu1", "t1")
SCHEMA = "ecdc-pertussis-model4-kernel-v1"
DAYS_PER_YEAR = 365.25


def validate_parameters(parameters):
    p = {k: np.asarray(parameters[k], dtype=float) for k in FIELDS}
    if not p["y1"].ndim == 1 or not p["y1"].size:
        raise ValueError("nonempty one-dimensional joint samples required")
    if any(v.shape != p["y1"].shape or not np.isfinite(v).all() for v in p.values()):
        raise ValueError("all seven columns must have equal finite lengths")
    if any((p[k] <= 0).any() for k in ("y1", "alpha", "y0", "mu1", "t1")):
        raise ValueError("trajectory parameters must be positive")
    if (p["yb"] != 0).any() or (p["r"] <= 1).any() or (p["y1"] <= p["y0"]).any():
        raise ValueError("this adapter requires model 4: yb=0, r>1, peak>baseline")
    if not np.allclose(np.log(p["y1"] / p["y0"]) / p["mu1"], p["t1"], rtol=1e-10, atol=1e-10):
        raise ValueError("inconsistent paired rise parameters and peak time")
    return p


def concentration(parameters, days):
    """Return time x draw source-model concentrations; days use source time origin."""
    p = validate_parameters(parameters)
    t = np.asarray(days, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("times must be a finite nonnegative one-dimensional day grid")
    elapsed = np.maximum(t[:, None] - p["t1"], 0)
    log_rise = np.log(p["y0"]) + np.minimum(t[:, None], p["t1"]) * p["mu1"]
    # logaddexp prevents overflowing the small/large power-law terms.
    with np.errstate(divide="ignore"):
        log_decay = np.logaddexp(
            (1 - p["r"]) * np.log(p["y1"]),
            np.log((p["r"] - 1) * p["alpha"]) + np.log(elapsed),
        ) / (1 - p["r"])
    return np.exp(np.where(t[:, None] <= p["t1"], log_rise, log_decay))


def threshold_crossings(parameters, threshold):
    """Times delimiting C(t)>threshold for each paired source-model draw."""
    p = validate_parameters(parameters)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")
    active = p["y1"] > threshold
    rise = np.maximum(np.log(threshold / p["y0"]) / p["mu1"], 0)
    decay = p["t1"] + (
        threshold ** (1 - p["r"]) - p["y1"] ** (1 - p["r"])
    ) / (p["alpha"] * (p["r"] - 1))
    return active, np.where(active, rise, 0), np.where(active, decay, 0)


def stationary_exceedance(parameters, threshold, annual_rate):
    """Per-draw P(C>q) under stationary Poisson last-event replacement, m=0.

    No finite-age, vaccination or measurement-error adjustment is included.
    At rate zero the no-event/infinite-lag limit is zero for positive thresholds.
    This integrated quantity is distinct from the fixed-time response kernel.
    """
    if not np.isfinite(annual_rate) or annual_rate < 0:
        raise ValueError("annual rate must be finite and nonnegative")
    active, start, end = threshold_crossings(parameters, threshold)
    rate = annual_rate / DAYS_PER_YEAR
    return np.where(active, np.exp(-rate * start) * (-np.expm1(-rate * (end - start))), 0)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    joint, out = args.joint_csv.resolve(), args.out.resolve()
    if joint.is_relative_to(ROOT) or out.is_relative_to(ROOT):
        raise ValueError("keep source parameter sample and run outputs outside thesis repository")
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty output directory")
    records = list(csv.DictReader(joint.open()))
    p = validate_parameters({k: [float(r[k]) for r in records] for k in FIELDS})
    days = [0, 1, 2, 3, 7, 14, 21, 28, 42, 56, 90, 180, 365.25, 730.5, 1095.75, 1826.25, 3652.5]
    c = concentration(p, days)
    rows = []
    for i, day in enumerate(days):
        upper = [(c[i] > q).mean() for q in (40, 80, 100)]
        categories = np.diff([0, *[1-q for q in upper], 1])
        if (categories < 0).any() or not np.isclose(categories.sum(), 1):
            raise ValueError("ordered category probabilities do not conserve mass")
        rows.append(dict(days_since_source_model_origin=day, parameter_draws=len(records),
                         p_le40=categories[0], p_gt40_le80=categories[1],
                         p_gt80_le100=categories[2], p_gt100=categories[3],
                         concentration_p025=float(np.quantile(c[i], .025)),
                         concentration_median=float(np.median(c[i])),
                         concentration_p975=float(np.quantile(c[i], .975)),
                         concentration_unit="source_IgG_PT_IU",
                         interval_type="source_response_distribution_not_parameter_CI",
                         empirical_china_result=False, formal_model_input=False))
    oracle = list(csv.DictReader(args.oracle.open()))
    comparisons = []
    for r in oracle:
        rate, q = float(r["annual_rate"]), float(r["threshold"])
        cdf = 1 - float(stationary_exceedance(p, q, rate).mean())
        expected = float(r["mean_cdf"])
        if int(r["returned_length"]) != len(records):
            raise ValueError("official CDF discarded rows; oracle is not a matched average")
        comparisons.append(dict(annual_rate=rate, threshold=q, official_cdf=expected,
                                python_cdf=cdf, absolute_difference=abs(cdf-expected),
                                parameter_draws=len(records)))
    if not comparisons or max(r["absolute_difference"] for r in comparisons) > 1e-10:
        raise ValueError("Python result disagrees with official R CDF")
    out.mkdir(parents=True)
    write_csv(out / "fixed_time_response_categories.csv", rows)
    write_csv(out / "official_r_cdf_comparison.csv", comparisons)
    files = {"joint_parameters": joint, "official_oracle": args.oracle, "adapter_code": Path(__file__)}
    metadata = dict(schema_version=SCHEMA, source_model="ECDC seroincidence 2.0.0 pertussisIgGPTParams4",
                    input_sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()},
                    joint_rows_preserved=True, source_draws=len(records), time_unit="days",
                    threshold_operator=">", day_conversion=DAYS_PER_YEAR,
                    interpretation="Source-model predictive response distribution, not China assay validation or incidence",
                    origin_status="must retain source-model origin; not automatically infection acquisition date",
                    uncertainty="Do not treat Monte Carlo rows as patients or binomial samples; no clinical CI inferred",
                    formal_model_input=False,
                    missing_for_empirical_fusion=["assay transport validation", "vaccination/background response", "compatible population and notification window"],
                    outputs={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(dict(response_rows=len(rows), oracle_rows=len(comparisons),
                         max_cdf_difference=max(r["absolute_difference"] for r in comparisons))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-csv", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
