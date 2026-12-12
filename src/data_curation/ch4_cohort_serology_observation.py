#!/usr/bin/env python3
"""Conditional last-response observation oracle, not a fitted China model.

Hazards are per day along a birth cohort, conditional on an explicitly assumed
inhomogeneous Poisson *response-origin* process. Episode counts / population
are not accepted as a substitute. The ECDC kernel remains a challenged external
scenario. No empirical transportability, infection-to-origin delay, response
probability, vaccination background or sampling mechanism is inferred here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch4_ecdc_pertussis_kernel import threshold_crossings

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])


def _simplex(values, ndim):
    p = np.asarray(values, dtype=float)
    if (p.ndim != ndim or p.shape[-1] < 2 or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0)):
        raise ValueError("finite category simplexes required")
    return p


def _history(lag_edges_days, response_hazard_per_day):
    edges = np.asarray(lag_edges_days, dtype=float)
    hazard = np.asarray(response_hazard_per_day, dtype=float)
    if (edges.ndim != 1 or not len(edges) or edges[0] != 0
            or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all()
            or hazard.shape != (len(edges)-1,) or not np.isfinite(hazard).all()
            or (hazard < 0).any()):
        raise ValueError("increasing lookback day edges from zero and nonnegative daily hazards required")
    with np.errstate(over="ignore"):
        cumulative = np.r_[0., np.cumsum(hazard*np.diff(edges))]
    if not np.isfinite(cumulative).all():
        raise ValueError("integrated response hazard overflow")
    return edges, hazard, cumulative


def last_response_mass(lag_edges_days, response_hazard_per_day):
    """Mass by newest-to-oldest lag bin and no response within the window.

    No-response mass does not imply no lifetime infection. The background must
    include pre-window, vaccine and maternal responses where scientifically
    appropriate, conditional on no response-origin event in this window.
    """
    edges, hazard, cumulative = _history(lag_edges_days, response_hazard_per_day)
    mass = np.exp(-cumulative[:-1]) * (-np.expm1(-hazard*np.diff(edges)))
    return mass, float(np.exp(-cumulative[-1]))


def category_probability(lag_edges_days, response_hazard_per_day, kernel_by_lag,
                         no_window_response_categories):
    """Exact for a kernel constant within each lag bin, with last-event reset.

    A midpoint kernel is an approximation; an unweighted lag-bin average need
    not equal the hazard-weighted conditional kernel. Use the continuous ECDC
    integrator below when its fixed scenario is intended.
    """
    mass, no_event = last_response_mass(lag_edges_days, response_hazard_per_day)
    return observe_last_response_mass(mass, no_event, kernel_by_lag,
                                      no_window_response_categories)


def observe_last_response_mass(last_response_bin_mass, no_window_response_mass,
                               kernel_by_lag, no_window_response_categories):
    """Observation interface for future explicit cohort response-tag dynamics.

    Input masses are mutually exclusive fractions among surviving, selected
    people at sampling. They need not be Poisson. They cannot be infection
    episode totals or independent per-month probabilities. The bin kernel must
    be conditional on that bin's within-bin lag distribution (or constant).
    """
    kernel = _simplex(kernel_by_lag, 2)
    background = _simplex(no_window_response_categories, 1)
    mass = np.asarray(last_response_bin_mass, dtype=float)
    no_event = no_window_response_mass
    if (mass.ndim != 1 or not np.isfinite(mass).all() or (mass < 0).any()
            or np.ndim(no_event) or not np.isfinite(no_event) or not 0 <= no_event <= 1
            or not np.isclose(mass.sum()+no_event, 1., atol=1e-12, rtol=0)):
        raise ValueError("mutually exclusive last-response and no-window-response masses must sum to one")
    if kernel.shape != (len(mass), len(background)):
        raise ValueError("one kernel simplex per lag bin with matching categories required")
    return no_event*background + mass @ kernel


def ecdc_category_probability(parameters, measured_thresholds, lag_edges_days,
                              response_hazard_per_day, no_window_response_categories,
                              *, measurement_slope, measurement_intercept):
    """Exact piecewise-hazard integration of the fixed ECDC paired draw kernel.

    Measurement equation is y = slope*x + intercept. Time since response origin
    must have the source kernel's time origin; it is NOT automatically time
    since infection acquisition. Paired draws are integrated, not patients.
    Background is supplied on the measured category scale. No additive boosting
    or arbitrary assay error is silently introduced.
    """
    edges, hazard, cumulative = _history(lag_edges_days, response_hazard_per_day)
    thresholds = np.asarray(measured_thresholds, dtype=float)
    if (thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all()
            or not (np.diff(thresholds) > 0).all()
            or np.ndim(measurement_slope) or np.ndim(measurement_intercept)
            or not np.isfinite([measurement_slope, measurement_intercept]).all()
            or measurement_slope <= 0):
        raise ValueError("ordered thresholds and finite positive affine measurement slope required")
    source_thresholds = (thresholds-measurement_intercept)/measurement_slope
    if (source_thresholds <= 0).any():
        raise ValueError("this source adapter requires strictly positive transformed thresholds")
    background = _simplex(no_window_response_categories, 1)
    if len(background) != len(thresholds)+1:
        raise ValueError("background must match ordered measured categories")
    exceedances = []
    for q in source_thresholds:
        active, rise, decay = threshold_crossings(parameters, float(q))
        integral = np.zeros_like(rise)
        for i, rate in enumerate(hazard):
            left = np.maximum(edges[i], rise)
            right = np.minimum(edges[i+1], decay)
            width = np.maximum(right-left, 0.)
            integral += np.where(active, np.exp(-cumulative[i]-rate*(left-edges[i]))
                                 * (-np.expm1(-rate*width)), 0.)
        exceedances.append(float(integral.mean()))
    # Exceedances here sum only event mass. Add the *entire* no-event background.
    event_mass = -np.expm1(-cumulative[-1])
    event_categories = -np.diff([event_mass, *exceedances, 0.])
    if event_categories.min() < -2e-13:
        raise ValueError("ordered response categories lost nonnegativity")
    return np.exp(-cumulative[-1])*background + event_categories


def cohort_hazard_path(calendar_edges_days, age_edges_days, calendar_age_hazard,
                       *, sample_day, sample_age_days):
    """Split calendar and birthday boundaries along the sampled birth cohort.

    Calendar is an arbitrary common day origin; ages use the same day unit.
    The supplied age hazard surface must already represent response origins in
    the target sample population. This helper does not infer local from national
    exposure or episode-count from person-level conditional hazards.
    Last age band may have an infinite upper bound; the calendar must end at
    sample_day. A shorter history than the lifespan requires a pre-window
    background. Birth truncation is exact; no events before birth are added.
    """
    calendar = np.asarray(calendar_edges_days, dtype=float)
    ages = np.asarray(age_edges_days, dtype=float)
    rates = np.asarray(calendar_age_hazard, dtype=float)
    if (calendar.ndim != 1 or len(calendar) < 2 or not np.isfinite(calendar).all()
            or not (np.diff(calendar) > 0).all() or ages.ndim != 1 or len(ages) < 2
            or ages[0] != 0 or not np.isfinite(ages[:-1]).all()
            or np.isnan(ages[-1]) or not (np.diff(ages) > 0).all()
            or rates.shape != (len(calendar)-1, len(ages)-1)
            or not np.isfinite(rates).all() or (rates < 0).any()
            or np.ndim(sample_day) or np.ndim(sample_age_days)
            or not np.isfinite([sample_day, sample_age_days]).all()
            or sample_age_days < 0 or sample_age_days >= ages[-1]
            or sample_day != calendar[-1]):
        raise ValueError("compatible calendar, age, sample clock and daily hazard surface required")
    birth = sample_day-sample_age_days
    start = max(birth, calendar[0])
    if start == sample_day:
        return np.array([0.]), np.array([])
    boundaries = np.unique(np.r_[start, sample_day, calendar, birth+ages[:-1]])
    boundaries = boundaries[(boundaries >= start) & (boundaries <= sample_day)]
    mid = (boundaries[:-1]+boundaries[1:])/2
    ci = np.searchsorted(calendar, mid, side="right")-1
    ai = np.searchsorted(ages, mid-birth, side="right")-1
    return sample_day-boundaries[::-1], rates[ci, ai][::-1]


def sample_mixture(category_rows, sampling_weights):
    """Mix known sample-composition weights, not national population by default."""
    rows = _simplex(category_rows, 2)
    weights = np.asarray(sampling_weights, dtype=float)
    if (weights.shape != (len(rows),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("explicit normalized sampling weights required")
    return weights @ rows


def numerical_counterexamples():
    """Synthetic mathematical examples; never observations or China estimates."""
    # Both populations have 50 earlier and 50 later episodes per 100 people.
    # Earlier responses are high at sampling; later responses are still rising.
    repeat_same_people = [0.5, 0.0, 0.5]  # no event, old last, recent last
    disjoint_people = [0.0, 0.5, 0.5]
    kernel = np.array([[1., 0.], [0., 1.]])  # recent then older
    response = category_probability([0., 1., 2.], [-np.log(.2)]*2, kernel, [1., 0.])
    lag, hazard = cohort_hazard_path([0., 10.], [0., 5., np.inf], [[.2, 0.]],
                                    sample_day=10., sample_age_days=10.)
    return dict(
        synthetic=True, formal_model_input=False,
        same_episode_totals=dict(population=100, old_episodes=50, recent_episodes=50,
                                repeat_last_mass=repeat_same_people,
                                disjoint_last_mass=disjoint_people,
                                repeat_positive_probability=0., disjoint_positive_probability=.5),
        different_event_operators=dict(per_bin_event_probability=.8,
                                       independent_any_positive=.8,
                                       last_response_positive=float(response[1]),
                                       naive_episode_convolution_at_two_events=2.,
                                       poisson_at_least_one_at_two_events=float(-np.expm1(-2.))),
        aging_path=dict(lag_edges_days=lag.tolist(), daily_hazards=hazard.tolist(),
                        true_at_least_one=float(-np.expm1(-np.sum(hazard*np.diff(lag)))),
                        fixed_sample_age_row_at_least_one=0.),
        identification=dict(response_rate_equivalence="lambda=0.1,eta=1 and lambda=0.5,eta=0.2 both kappa=0.1",
                            notification_equivalence="rho=0.2 and rho=0.04 both lambda*rho=0.02",
                            consequence="free lambda, response fraction eta and reporting rho are not jointly identified"))


def run(out):
    out = out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        raise ValueError("use an empty external directory for synthetic validation output")
    out.mkdir(parents=True, exist_ok=True)
    (out/"code").mkdir()
    sources = [Path(__file__), Path(__file__).with_name("ch4_ecdc_pertussis_kernel.py")]
    hashes = {}
    for source in sources:
        shutil.copy2(source, out/"code"/source.name)
        hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    results = numerical_counterexamples()
    results["code_sha256"] = hashes
    (out/"counterexamples.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
