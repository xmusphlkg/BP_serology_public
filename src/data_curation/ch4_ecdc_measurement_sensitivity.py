#!/usr/bin/env python3
"""Four fixed measurement scenarios for S86 external-response compatibility.

Historical assay regression is a stress scenario, not a correction for a 2017
batch. Reference-assignment shifts are not assay-error confidence bounds.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch4_ecdc_empirical_compatibility import finite_exceedance, load_counts, bootstrap, write_csv
from ch4_ecdc_pertussis_kernel import FIELDS, validate_parameters

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SCENARIOS = (
    dict(name="nominal", slope=1.0, intercept=0.0, role="S99_nominal_main_analysis"),
    dict(name="reference_assignment_335_over_368", slope=335/368, intercept=0.0,
         role="reference_assignment_perturbation_not_assay_error_CI"),
    dict(name="reference_assignment_335_over_315", slope=335/315, intercept=0.0,
         role="reference_assignment_perturbation_not_assay_error_CI"),
    dict(name="historical_Serion_2008", slope=0.30, intercept=28.4,
         role="historical_reference_serum_stress_not_2017_batch_calibration"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_thresholds(slope, intercept, *, no_event_source_background=0.0):
    if not np.isfinite([slope, intercept, no_event_source_background]).all() or slope <= 0:
        raise ValueError("finite positive slope and finite intercept/background required")
    mapped_background = slope*no_event_source_background+intercept
    if mapped_background >= 40:
        raise ValueError("this fixed-background analysis requires mapped no-event background below 40")
    thresholds = (np.array([40., 100.])-intercept)/slope
    if (thresholds <= 0).any():
        raise ValueError("source thresholds must remain positive")
    return thresholds


def measurement_categories(parameters, rates, age_low, age_high, slope, intercept):
    thresholds = source_thresholds(slope, intercept)
    exceed = [finite_exceedance(parameters, threshold, rates, age_low, age_high)
              for threshold in thresholds]
    q = np.column_stack((1-exceed[0], exceed[0]-exceed[1], exceed[1]))
    if (q < -1e-12).any() or not np.allclose(q.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ArithmeticError("affine ordered categories do not conserve probability")
    return np.maximum(q, 0)


def run(args):
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        raise ValueError("use an empty external run directory")
    if args.grid_intervals != 5600 or args.bootstrap != 2000 or args.seed != 20261026:
        raise ValueError("frozen protocol: 5601 points, 2000 bootstrap replicates, seed 20261026")
    if digest(args.joint_csv) != '2b7f6edb06ee20c52401b3d8f0e872b0ec08e8f38170243952c7d2cc33f2e0f6':
        raise ValueError("source joint parameter version differs from S99")
    if digest(args.counts) != '577b94fb94809567ecfd251534ed195f2364b8a4b8f92e340c5e2a4b0d22af8f':
        raise ValueError("registered S86 input changed")
    records = list(csv.DictReader(args.joint_csv.open()))
    p = validate_parameters({k:[float(row[k]) for row in records] for k in FIELDS})
    counts, ages, labels = load_counts(args.counts)
    out.mkdir(parents=True)
    code_dir, input_dir = out/'code', out/'inputs'
    code_dir.mkdir();input_dir.mkdir()
    source_files = [Path(__file__), Path(__file__).with_name('ch4_ecdc_empirical_compatibility.py'),
                    Path(__file__).with_name('ch4_ecdc_pertussis_kernel.py')]
    for path in source_files:shutil.copy2(path,code_dir/path.name)
    for path in [args.joint_csv,args.counts,args.s99_results]:shutil.copy2(path,input_dir/path.name)
    evidence=[args.evidence_dir/name for name in ['PMC3008456.html','PMC2650870.html','Riffelmann2010_Figure2.jpg']]
    sources = {str(path):digest(path) for path in [args.joint_csv,args.counts,args.s99_results,*source_files,*evidence]}
    log_rates = np.linspace(-14,14,5601);rates=np.exp(log_rates)
    metadata=dict(protocol_version='S86_four_fixed_measurement_scenarios_v1',status='planned_before_fitting',
                  scenarios=SCENARIOS,threshold_mapping='source_q=(observed_q-intercept)/slope',
                  no_event_source_background=0.0,mapped_background_is_structural_not_observed=True,
                  age_assumption='uniform_within_reported_age_band',age_intervals=ages,
                  log_rate_range=[-14,14],grid_points=5601,rate_branches=['full_log_grid','kappa_at_most_one'],
                  seed=args.seed,bootstrap_replicates=args.bootstrap,
                  bootstrap='parametric_multinomial; independent_age_groups; every_replicate_refitted_on_same_grid',
                  observed_individuals=int(counts.sum()),age_groups=4,joint_parameter_rows=len(records),
                  input_and_code_sha256=sources,
                  evidence_urls=['https://pmc.ncbi.nlm.nih.gov/articles/PMC3008456/',
                                 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2650870/'],
                  uncertainty='MC_tail_count_interval_only; no_assay_coefficient_or_source_hyperparameter_uncertainty',
                  no_event_category=[1,0,0],
                  interpretation='conditional_measurement_structure_sensitivity_not_China_infection_rate',
                  formal_model_input=False,preserve_S99_nominal_mismatch_as_main=True)
    (out/'run_plan.json').write_text(json.dumps(metadata,indent=2)+'\n')
    summaries,fitted,threshold_rows=[],[],[]
    with (out/'full_grid_profiles.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['scenario','age_group','log_kappa','kappa',
                                                'log_likelihood_unnormalized','p_lt40','p_40_to_lt100','p_ge100'])
        writer.writeheader()
        for scenario in SCENARIOS:
            name,slope,intercept=scenario['name'],scenario['slope'],scenario['intercept']
            thresholds=source_thresholds(slope,intercept)
            threshold_rows.append(dict(scenario=name,slope=slope,intercept=intercept,
                                       source_threshold_40=thresholds[0],source_threshold_100=thresholds[1],
                                       mapped_no_event_source_zero=intercept,scenario_role=scenario['role']))
            kernels=[]
            for g,(lo,hi) in enumerate(ages):
                q=measurement_categories(p,rates,lo,hi,slope,intercept);kernels.append(q)
                ll=np.log(np.maximum(q,np.finfo(float).tiny))@counts[g]
                writer.writerows(dict(scenario=name,age_group=labels[g]['age_group_raw'],
                                     log_kappa=float(log_rates[j]),kappa=float(rates[j]),
                                     log_likelihood_unnormalized=float(ll[j]),p_lt40=float(q[j,0]),
                                     p_40_to_lt100=float(q[j,1]),p_ge100=float(q[j,2])) for j in range(len(rates)))
            for branch,selected in [('full_log_grid',np.arange(len(rates))),('kappa_at_most_one',np.flatnonzero(rates<=1))]:
                q=[k[selected] for k in kernels]
                summary,indices,deviances=bootstrap(counts,q,np.random.default_rng(args.seed),args.bootstrap)
                row=dict(scenario=name,rate_branch=branch,source_id='S86',tested=int(counts.sum()),
                         age_groups=4,scenario_role=scenario['role'],**summary,
                         inference='measurement_structure_compatibility_not_infection_rate')
                summaries.append(row)
                for g,index in enumerate(indices):
                    fitted.append(dict(scenario=name,rate_branch=branch,age_group=labels[g]['age_group_raw'],
                                       tested=int(counts[g].sum()),diagnostic_kappa=float(rates[selected[index]]),
                                       grid_boundary=bool(index in (0,len(selected)-1)),deviance=deviances[g],
                                       **{f'observed_category_{c}':int(counts[g,c]) for c in range(3)},
                                       **{f'predicted_category_{c}':float(q[g][index,c]*counts[g].sum()) for c in range(3)},
                                       infection_rate_interpretation_supported=False))
                print(json.dumps(row),flush=True)
            write_csv(out/'compatibility.csv',summaries)
            write_csv(out/'fitted_category_checks.csv',fitted)
    write_csv(out/'measurement_thresholds.csv',threshold_rows)
    baseline=list(csv.DictReader(args.s99_results.open()))
    original=next(x for x in baseline if x['age_assumption']=='uniform_within_reported_age_band' and x['rate_domain']=='full_log_grid')
    current=summaries[0]
    difference=abs(float(original['deviance'])-current['deviance'])
    if difference>1e-8 or int(original['exceedances'])!=current['exceedances']:
        raise ArithmeticError('nominal scenario fails to reproduce S99')
    metadata.update(status='completed',nominal_S99_absolute_deviance_difference=difference,
                    outputs={path.name:digest(path) for path in out.glob('*.csv')})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint-csv',type=Path,required=True)
    parser.add_argument('--counts',type=Path,default=ROOT/'data/tables/ch4_shaanxi_serology_2017.csv')
    parser.add_argument('--s99-results',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261026)
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--grid-intervals',type=int,default=5600)
    run(parser.parse_args())
