#!/usr/bin/env python3
"""Test an external antibody-response model against real ordered adult counts.

This is a conditional model-compatibility analysis, not a national infection
posterior. The fixed ECDC joint response distribution is integrated over a
constant Poisson last-response process and an explicit age distribution. No
event implies antibody below both thresholds; vaccine/background/assay error
are absent structural assumptions, not empirical findings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.special import exprel, xlogy
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch4_ecdc_pertussis_kernel import FIELDS, threshold_crossings, validate_parameters

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SCHEMA = "ch4-external-response-compatibility-v1"


def finite_exceedance(parameters, threshold, rates, age_low, age_high):
    """Mean P(C>q) over paired responses and uniform attained age [low,high).

    Equal age bounds select a point age. Rates and ages are in years. Rate zero
    has zero exceedance because the explicitly chosen no-event background is 0.
    """
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 1 or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("rates must be finite nonnegative one-dimensional values")
    if not np.isfinite([age_low, age_high]).all() or age_low < 0 or age_high < age_low:
        raise ValueError("require finite 0 <= age_low <= age_high")
    active, start, end = threshold_crossings(parameters, threshold)
    start, end = start / 365.25, end / 365.25
    result = np.zeros(len(rates))
    for offset in range(0, len(rates), 100):
        r = rates[offset:offset + 100, None]
        if age_low == age_high:
            width = np.maximum(np.minimum(end, age_low) - start, 0)
            q = np.exp(-r * start) * (-np.expm1(-r * width))
        else:
            a = np.maximum(age_low, start)
            width = np.maximum(np.minimum(age_high, end) - a, 0)
            # Integral of exp(-r*start)-exp(-r*age), avoiding subtraction
            # of almost equal exponentials and division by a zero rate.
            partial = width * np.exp(-r * start) * (
                -np.expm1(-r * (a - start) + np.log(exprel(-r * width)))
            )
            tail = np.maximum(age_high - np.maximum(age_low, end), 0)
            plateau = tail * np.exp(-r * start) * (-np.expm1(-r * (end - start)))
            q = (partial + plateau) / (age_high - age_low)
        result[offset:offset + 100] = np.where(active, q, 0).mean(axis=1)
    if not np.isfinite(result).all() or (result < -1e-12).any() or (result > 1 + 1e-12).any():
        raise ArithmeticError("invalid integrated exceedance")
    return np.clip(result, 0, 1)


def categories(parameters, rates, low, high):
    q40 = finite_exceedance(parameters, 40, rates, low, high)
    q100 = finite_exceedance(parameters, 100, rates, low, high)
    q = np.column_stack((1 - q40, q40 - q100, q100))
    if (q < -1e-12).any() or not np.allclose(q.sum(1), 1, rtol=0, atol=1e-12):
        raise ArithmeticError("ordered probabilities must conserve mass")
    return np.maximum(q, 0)


def load_counts(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 5 or any(r["source_id"] != "S86" for r in rows) or rows[-1]["age_group_raw"] != "Total":
        raise ValueError("require four S86 adult age rows and one final validation total")
    total = rows[-1]
    rows = rows[:-1]
    counts, ages = [], []
    for row, expected in zip(rows, [(18, 30), (30, 40), (40, 50), (50, 60)]):
        age = (int(row["age_start_years"]), int(row["age_end_years"]) + 1)
        if age != expected:
            raise ValueError("age labels or order do not match the registered S86 table")
        y = [int(row[k]) for k in ("anti_pt_lt40_n", "anti_pt_40_100_n", "anti_pt_ge100_n")]
        if min(y) < 0 or sum(y) != int(row["tested"]) or sum(y[1:]) != int(row["anti_pt_ge40_positive_n"]):
            raise ValueError("ordered categories and nested counts do not agree")
        counts.append(y); ages.append(age)
    total_counts = [int(total[k]) for k in ("anti_pt_lt40_n", "anti_pt_40_100_n", "anti_pt_ge100_n")]
    if not np.array_equal(np.sum(counts, axis=0), total_counts) or sum(total_counts) != int(total["tested"]):
        raise ValueError("published total does not match age counts")
    return np.array(counts), ages, rows


def profile(counts, probabilities):
    """Finite-grid MLE; no monotonicity or unimodality is assumed."""
    counts = np.asarray(counts)
    if (counts < 0).any() or not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("counts must be nonnegative integers")
    # Floor is only a numerical log guard at degenerate far-tail grid points.
    logq = np.log(np.maximum(probabilities, np.finfo(float).tiny))
    ll = counts @ logq.T
    best = np.argmax(ll, axis=-1)
    maximum = np.take_along_axis(ll, np.asarray(best)[..., None], axis=-1)[..., 0]
    totals = counts.sum(axis=-1, keepdims=True)
    saturated = xlogy(counts, np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)).sum(-1)
    return best, np.maximum(2 * (saturated - maximum), 0)


def bootstrap(counts, q, rng, replicates):
    """Refit every replicate on the identical, predeclared finite rate grid."""
    observed_best, observed_d = [], []
    simulated_d = np.zeros(replicates)
    for y, probabilities in zip(counts, q):
        index, deviance = profile(y, probabilities)
        observed_best.append(int(index)); observed_d.append(float(deviance))
        sampled = rng.multinomial(int(y.sum()), probabilities[index], size=replicates)
        _, ds = profile(sampled, probabilities)
        simulated_d += ds
    observed = float(sum(observed_d))
    exceeded = int((simulated_d >= observed).sum())
    lower = 0. if exceeded == 0 else float(beta.ppf(.025, exceeded, replicates-exceeded+1))
    upper = 1. if exceeded == replicates else float(beta.ppf(.975, exceeded+1, replicates-exceeded))
    return dict(deviance=observed, bootstrap_replicates=replicates, exceedances=exceeded,
                bootstrap_p_plus_one=(exceeded+1)/(replicates+1),
                mc_tail_probability_lower=lower, mc_tail_probability_upper=upper,
                mc_interval_definition="Clopper-Pearson for Monte Carlo tail count, not clinical uncertainty"), observed_best, observed_d


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(args):
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        raise ValueError("use an empty external run directory")
    if args.bootstrap < 100 or args.grid_intervals < 100 or args.grid_intervals % 2:
        raise ValueError("at least 100 replicates and an even grid_intervals >= 100 required")
    with args.joint_csv.open() as handle:
        records = list(csv.DictReader(handle))
    p = validate_parameters({k: [float(row[k]) for row in records] for k in FIELDS})
    y, ages, source_rows = load_counts(args.counts)
    log_rates = np.linspace(-14, 14, args.grid_intervals + 1)
    rates = np.exp(log_rates)
    out.mkdir(parents=True)
    results, fitted, comparisons = [], [], []
    for age_mode in ("uniform_within_reported_age_band", "lower_age_endpoint", "upper_age_endpoint"):
        kernels = [categories(p, rates, lo, hi) if age_mode.startswith("uniform") else
                   categories(p, rates, lo if age_mode.startswith("lower") else hi,
                              lo if age_mode.startswith("lower") else hi) for lo, hi in ages]
        for rate_mode, selected in (("full_log_grid", np.arange(len(rates))),
                                    ("rate_at_most_one_per_year_structural_scenario", np.flatnonzero(rates <= 1))):
            q = [k[selected] for k in kernels]
            rng = np.random.default_rng(args.seed)
            summary, indices, deviances = bootstrap(y, q, rng, args.bootstrap)
            results.append(dict(source_id="S86", age_assumption=age_mode, rate_domain=rate_mode,
                                tested=int(y.sum()), age_groups=4, **summary,
                                interpretation="conditional_external_model_compatibility_not_infection_estimate"))
            for g, (index, d) in enumerate(zip(indices, deviances)):
                row = dict(source_id="S86", age_group=source_rows[g]["age_group_raw"],
                           age_assumption=age_mode, rate_domain=rate_mode, tested=int(y[g].sum()),
                           diagnostic_response_rate=float(rates[selected[index]]),
                           rate_unit="last_response_events_per_person_year_under_fixed_source_model",
                           deviance=d, grid_boundary=bool(index in (0, len(selected)-1)),
                           infection_rate_interpretation_supported=False)
                for c in range(3):
                    row[f"observed_category_{c}"] = int(y[g,c])
                    row[f"predicted_category_{c}"] = float(q[g][index,c]*y[g].sum())
                fitted.append(row)
        for g, k in enumerate(kernels):
            for rate in (.001, .01, .1, 1, 10, 100, 1000, 10000):
                lo,hi=ages[g]
                if age_mode.startswith("lower"):hi=lo
                if age_mode.startswith("upper"):lo=hi
                qq=categories(p,np.array([rate]),lo,hi)[0]
                comparisons.append(dict(age_group=source_rows[g]["age_group_raw"],age_assumption=age_mode,
                                         annual_response_rate=rate,p_ge40=float(qq[1:].sum()),p_ge100=float(qq[2])))
    write_csv(out/'compatibility.csv', results)
    write_csv(out/'fitted_category_checks.csv', fitted)
    write_csv(out/'rate_curve_checks.csv', comparisons)
    metadata=dict(schema_version=SCHEMA,source_id="S86",seed=args.seed,
                  input_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                (args.joint_csv,args.counts,Path(__file__),Path(__file__).with_name('ch4_ecdc_pertussis_kernel.py'))},
                  log_rate_range=[-14,14],grid_intervals=args.grid_intervals,
                  threshold_boundaries="continuous source model: equality has zero probability; original counts retained",
                  joint_draws=len(records),formal_fusion_result=False,
                  assumptions=["fixed ECDC response mixture; no hyperparameter uncertainty propagation",
                               "last event replaces prior response; no additive boosting",
                               "constant response event rate since birth",
                               "no-event background below both thresholds; no vaccine contribution",
                               "nominal assay scale and no measurement noise",
                               "independent multinomial sampling within each age band; no cluster correction",
                               "age endpoints are sensitivity scenarios, not confidence bounds"],
                  interpretation="empirical counts test a conditional external-response model; diagnostic rate is not validated incidence",
                  outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'code').mkdir()
    for source in (Path(__file__),Path(__file__).with_name('ch4_ecdc_pertussis_kernel.py')):
        shutil.copy2(source,out/'code'/source.name)
    print(json.dumps(results))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--joint-csv',type=Path,required=True)
    ap.add_argument('--counts',type=Path,default=ROOT/'data/tables/ch4_shaanxi_serology_2017.csv')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=20261026)
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--grid-intervals',type=int,default=2800)
    run(ap.parse_args())
