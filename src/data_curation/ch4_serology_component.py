#!/usr/bin/env python3
"""Fit the regional antibody observation component, not infection burden.

The source-native multinomial groups have independent Dirichlet priors. The
analytic posterior is an oracle for the Stan implementation and for power-
likelihood sensitivity analyses. No population weighting or infection mapping
is inferred. All draws, compilation products and synthetic recovery data stay
outside the thesis checkout; only aggregate summaries may be synchronized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch4_serology_joint_categories as joint

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SCHEMA = "ch4-regional-antibody-component-v1"
ENDPOINTS = {"S84": (">=40 IU/mL", ">100 IU/mL"), "S87": (">=80 IU/mL", ">=100 IU/mL")}
ALPHAS = (0.25, 0.5, 1.0)
DEFFS = (1.0, 2.0, 4.0)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("empty aggregate output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_groups():
    groups, provenance = [], []
    for source, spec in joint.SPECS.items():
        path = ROOT / "data/serology/raw_provenance/shared_web" / spec["directory"] / "aggregate" / (spec["stem"] + ".csv")
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        _, source_groups = joint.prepare_source(source, rows)
        for group in source_groups:
            raw = next(r for r in rows if r["age_group_raw"] == group["age_group_raw"])
            group.update(location=raw["location"], period_start=raw["sample_start_date"],
                         period_end=raw["sample_end_date"],
                         period_precision="month bounds" if source == "S84" else "year bounds")
        groups.extend(source_groups)
        provenance.append({"source_id": source, "path": str(path), "sha256": sha(path),
                           "excluded_measure": spec.get("excluded_measure", "none")})
    if len({g["group_id"] for g in groups}) != len(groups):
        raise ValueError("duplicate observation group")
    return groups, provenance


def posterior_parameters(counts, alpha=0.5, deff=1.0):
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(deff) or deff < 1:
        raise ValueError("alpha must be positive and DEFF >= 1")
    values = np.asarray([joint.integer(x, "count") for x in counts], dtype=float)
    if len(values) != 3 or values.sum() <= 0:
        raise ValueError("expected a nonempty three-category observation")
    return alpha + values / deff


def endpoint_summary(counts, alpha=0.5, deff=1.0):
    concentration = posterior_parameters(counts, alpha, deff)
    total = concentration.sum()
    return [{"posterior_mean": float(concentration[k:].sum() / total),
             "ci95_lower": float(beta.ppf(.025, concentration[k:].sum(), concentration[:k].sum())),
             "ci95_upper": float(beta.ppf(.975, concentration[k:].sum(), concentration[:k].sum()))}
            for k in (1, 2)]


def analytic_tables(groups):
    output = []
    for group in groups:
        for alpha in ALPHAS:
            for deff in DEFFS:
                for j, estimate in enumerate(endpoint_summary(group["counts"], alpha, deff)):
                    output.append({
                        "analysis_id": SCHEMA, "input_source_id": group["source_id"],
                        "observation_group": group["group_id"], "age_group_raw": group["age_group_raw"],
                        "location": group["location"], "period_start": group["period_start"],
                        "period_end": group["period_end"], "period_precision": group["period_precision"],
                        "endpoint": ENDPOINTS[group["source_id"]][j],
                        "positive": sum(group["counts"][j+1:]), "tested": group["tested"],
                        "observed_proportion": sum(group["counts"][j+1:]) / group["tested"],
                        "alpha_per_category": alpha, "assumed_design_effect": deff, **estimate,
                        "interval_type": "equal_tail_Bayesian_credible_conditional_on_working_likelihood",
                        "estimand": "antibody_threshold_probability_in_source_sampling_frame",
                        "inference_method": "exact_Dirichlet_posterior", "national_infection_estimate": "false",
                    })
    return output


def synthetic_recovery(seed=20261026, replicates=1000):
    """Fixed-truth repeated simulation: not prior SBC or full-model recovery."""
    rng = np.random.default_rng(seed)
    records = []
    for label, p in {"rare": [.998, .001, .001], "adolescent_like": [.9, .07, .03],
                     "higher_antibody": [.58, .08, .34]}.items():
        for n in (100, 350, 700):
            counts = rng.multinomial(n, p, size=replicates)
            posterior = counts + .5
            for j in (1, 2):
                a, b = posterior[:, j:].sum(axis=1), posterior[:, :j].sum(axis=1)
                truth = sum(p[j:]); means = a / (a+b)
                lower, upper = beta.ppf(.025, a, b), beta.ppf(.975, a, b)
                covered = int(((lower <= truth) & (truth <= upper)).sum())
                coverage = covered / replicates
                records.append({"simulation": "fixed_truth_multinomial_parameter_recovery",
                    "scenario": label, "tested_per_replicate": n, "threshold_index": j,
                    "true_probability": truth, "replicates": replicates, "seed": seed,
                    "mean_bias": float(np.mean(means-truth)),
                    "rmse": float(np.sqrt(np.mean((means-truth)**2))), "covered_replicates": covered,
                    "coverage_95": coverage, "coverage_mcse": math.sqrt(coverage*(1-coverage)/replicates),
                    "synthetic": "true", "inference": "exact_conjugate_component_not_full_fusion"})
    return records


def stan_program():
    function = (ROOT / "src/data_curation/ch4_serology_joint_functions.stan").read_text()
    return "functions {\n" + function + "\n}\n" + r"""
data {
  int<lower=1> G;
  array[G,3] int<lower=0> counts;
  real<lower=0> alpha;
}
parameters { array[G] simplex[3] p; }
model {
  for (g in 1:G) {
    vector[2] exceedance;
    p[g] ~ dirichlet(rep_vector(alpha, 3));
    exceedance[1] = p[g][2] + p[g][3];
    exceedance[2] = p[g][3];
    target += nested_serology_lpmf(counts[g] | exceedance);
  }
}
generated quantities {
  array[G] vector[2] threshold_probability;
  array[G,3] int posterior_predictive;
  array[G,3] int prior_predictive;
  for (g in 1:G) {
    vector[3] prior_p = dirichlet_rng(rep_vector(alpha, 3));
    threshold_probability[g][1] = p[g][2] + p[g][3];
    threshold_probability[g][2] = p[g][3];
    posterior_predictive[g] = multinomial_rng(p[g], sum(counts[g]));
    prior_predictive[g] = multinomial_rng(prior_p, sum(counts[g]));
  }
}
"""


def fit_component(groups, run_dir, seed, warmup, sampling):
    import cmdstanpy
    path = run_dir / "regional_antibody_model.stan"
    path.write_text(stan_program())
    data = {"G": len(groups), "counts": [g["counts"] for g in groups], "alpha": .5}
    write_json(run_dir / "stan_data.json", data)
    model = cmdstanpy.CmdStanModel(stan_file=str(path))
    fit = model.sample(data=str(run_dir / "stan_data.json"), chains=4, parallel_chains=4,
                       iter_warmup=warmup, iter_sampling=sampling, seed=seed,
                       adapt_delta=.95, max_treedepth=12, show_progress=False,
                       output_dir=str(run_dir / "chains"))
    summary = fit.summary(sig_figs=9)
    summary.to_csv(run_dir / "diagnostics_all.csv")
    params = summary.loc[[name for name in summary.index if name.startswith("p[") or name.startswith("threshold_probability[")]]
    params.to_csv(run_dir / "aggregate/parameter_diagnostics.csv", index_label="parameter")
    methods = fit.method_variables()
    energy = methods["energy__"]
    ebfmi = np.mean(np.diff(energy, axis=0)**2, axis=0) / np.var(energy, axis=0)
    diagnostic = {"chains": 4, "warmup_per_chain": warmup, "sampling_per_chain": sampling,
        "seed": seed, "max_rhat": float(params["R_hat"].max()),
        "min_bulk_ess": float(params["ESS_bulk"].min()), "min_tail_ess": float(params["ESS_tail"].min()),
        "divergences": int(methods["divergent__"].sum()),
        "max_treedepth_hits": int((methods["treedepth__"] >= 12).sum()),
        "min_ebfmi": float(ebfmi.min()), "ebfmi_by_chain": ebfmi.tolist(),
        "finite_diagnostics": bool(np.isfinite(params[["R_hat", "ESS_bulk", "ESS_tail"]].to_numpy()).all() and np.isfinite(ebfmi).all()),
        "cmdstanpy_version": cmdstanpy.__version__, "cmdstan_version": list(cmdstanpy.cmdstan_version())}
    oracle, predictions = [], []
    draws = fit.stan_variable("threshold_probability")
    replicated = {name: fit.stan_variable(name) for name in ("prior_predictive", "posterior_predictive")}
    for i, group in enumerate(groups):
        for j, exact in enumerate(endpoint_summary(group["counts"])):
            parameter = f"threshold_probability[{i+1},{j+1}]"
            mcse = float(summary.loc[parameter, "MCSE"])
            mean = float(draws[:, i, j].mean())
            concentration = posterior_parameters(group["counts"])
            a, b = concentration[j+1:].sum(), concentration[:j+1].sum()
            exact_sd = math.sqrt(a*b / ((a+b)**2*(a+b+1)))
            sample_sd = float(draws[:, i, j].std(ddof=1))
            tail_ess = float(summary.loc[parameter, "ESS_tail"])
            quantile_errors = []
            for q, label in ((.025, "lower"), (.975, "upper")):
                exact_q = exact["ci95_" + label]
                sample_q = float(np.quantile(draws[:, i, j], q))
                approximate_se = math.sqrt(q*(1-q)/tail_ess) / beta.pdf(exact_q, a, b)
                quantile_errors.append(abs(sample_q-exact_q)/approximate_se)
            oracle.append({"observation_group": group["group_id"], "endpoint": ENDPOINTS[group["source_id"]][j],
                "exact_mean": exact["posterior_mean"], "stan_mean": mean, "stan_mcse": mcse,
                "exact_sd": exact_sd, "stan_sd": sample_sd,
                "sd_relative_error": abs(sample_sd-exact_sd)/exact_sd,
                "exact_lower_95": exact["ci95_lower"], "stan_lower_95": float(np.quantile(draws[:, i, j],.025)),
                "exact_upper_95": exact["ci95_upper"], "stan_upper_95": float(np.quantile(draws[:, i, j],.975)),
                "max_quantile_error_approx_mcse": max(quantile_errors),
                "absolute_error": abs(mean-exact["posterior_mean"]),
                "error_in_mcse_units": abs(mean-exact["posterior_mean"])/mcse})
            for kind, counts in replicated.items():
                values = counts[:, i, j+1:].sum(axis=1)
                observed = sum(group["counts"][j+1:])
                predictions.append({"observation_group": group["group_id"], "endpoint": ENDPOINTS[group["source_id"]][j],
                    "prediction_type": kind, "tested": group["tested"], "observed_positive": observed,
                    "predictive_mean": float(values.mean()), "predictive_lower_95": float(np.quantile(values,.025)),
                    "predictive_upper_95": float(np.quantile(values,.975)),
                    "posterior_predictive_tail_ge_observed": float(np.mean(values >= observed)),
                    "interpretation": "internal_working_model_check_not_external_validation"})
    diagnostic["max_oracle_error_mcse_units"] = max(r["error_in_mcse_units"] for r in oracle)
    diagnostic["max_oracle_quantile_error_approx_mcse"] = max(r["max_quantile_error_approx_mcse"] for r in oracle)
    diagnostic["max_oracle_sd_relative_error"] = max(r["sd_relative_error"] for r in oracle)
    diagnostic["predictive_counts_conserve_denominators"] = bool(all(np.all(c.sum(axis=2) == np.array([g["tested"] for g in groups])) and np.all(c>=0) for c in replicated.values()))
    diagnostic["draws_preserve_nested_probabilities"] = bool(np.all(draws[:,:,0] >= draws[:,:,1]))
    diagnostic["component_sampling_checks_passed"] = bool(diagnostic["finite_diagnostics"] and diagnostic["max_rhat"] < 1.01
        and diagnostic["min_bulk_ess"] >= 400 and diagnostic["min_tail_ess"] >= 400
        and diagnostic["divergences"] == 0 and diagnostic["max_treedepth_hits"] == 0
        and diagnostic["min_ebfmi"] >= .3 and diagnostic["max_oracle_error_mcse_units"] <= 5
        and diagnostic["max_oracle_quantile_error_approx_mcse"] <= 5
        and diagnostic["max_oracle_sd_relative_error"] <= .1
        and diagnostic["draws_preserve_nested_probabilities"] and diagnostic["predictive_counts_conserve_denominators"])
    write_csv(run_dir / "aggregate/analytic_stan_comparison.csv", oracle)
    write_csv(run_dir / "aggregate/predictive_checks.csv", predictions)
    return diagnostic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--sampling", type=int, default=2000)
    parser.add_argument("--recovery-replicates", type=int, default=1000)
    args = parser.parse_args(argv)
    run = args.run_dir.expanduser().resolve()
    if run.is_relative_to(ROOT):
        raise ValueError("fitted objects must stay outside the thesis checkout")
    if run.exists() and any(run.iterdir()):
        raise ValueError("run directory must be new or empty; do not overwrite an existing run")
    if min(args.warmup, args.sampling, args.recovery_replicates) <= 0:
        raise ValueError("iteration and replicate counts must be positive")
    groups, provenance = load_groups()
    (run / "aggregate").mkdir(parents=True, exist_ok=True)
    (run / "code").mkdir()
    for path in (Path(__file__), ROOT / "src/data_curation/ch4_serology_joint_categories.py", ROOT / "src/data_curation/ch4_serology_joint_functions.stan"):
        (run / "code" / path.name).write_bytes(path.read_bytes())
    status = {"schema_version": SCHEMA, "status": "running", "input_sources": provenance,
        "estimand": "antibody_threshold_probability_in_source_sampling_frame",
        "observation_groups": len(groups), "national_infection_estimates_available": False,
        "formal_fusion_ready": False, "observation_component_posterior_available": False,
        "population_weights_available": False, "cluster_structure_estimated": False,
        "conditional_individual_independence_assumed": True, "saturated_component": True,
        "prior_alpha_per_category": .5, "sensitivity_alphas": ALPHAS, "assumed_deff_grid": DEFFS,
        "code_sha256": sha(Path(__file__)), "run_directory": str(run)}
    write_json(run / "run_status.json", status)
    write_json(run / "groups.json", groups)
    try:
        table = analytic_tables(groups)
        write_csv(run / "aggregate/antibody_sensitivity.csv", table)
        write_csv(run / "aggregate/antibody_posterior.csv", [r for r in table if r["alpha_per_category"] == .5 and r["assumed_design_effect"] == 1])
        recovery = synthetic_recovery(args.seed, args.recovery_replicates)
        write_csv(run / "aggregate/synthetic_recovery.csv", recovery)
        status["diagnostics"] = fit_component(groups, run, args.seed, args.warmup, args.sampling)
        status["status"] = "component_fit_completed" if status["diagnostics"]["component_sampling_checks_passed"] else "component_fit_completed_checks_failed"
        status["observation_component_posterior_available"] = True
        status["recovery_scope"] = "fixed_truth_exact_component_simulations; not full_fusion_recovery_or_prior_SBC"
        status["recovery_min_coverage"] = min(r["coverage_95"] for r in recovery)
        status["recovery_max_coverage"] = max(r["coverage_95"] for r in recovery)
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        write_json(run / "run_status.json", status)
        raise
    write_json(run / "run_status.json", status)
    write_json(run / "aggregate/run_summary.json", status)
    print(json.dumps({k: status[k] for k in ("status", "observation_groups", "diagnostics")}, ensure_ascii=False))
    return 0 if status["diagnostics"]["component_sampling_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
