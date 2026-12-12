#!/usr/bin/env python3
"""Prespecified S83 adult challenge of fixed ECDC anti-PT response categories.

Only conditional response-model compatibility is tested. Diagnostic event rates
are not validated infection estimates. This runner never modifies S86 results.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ch4_ecdc_empirical_compatibility import bootstrap, finite_exceedance, write_csv
from ch4_ecdc_pertussis_kernel import FIELDS, validate_parameters

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
JOINT_HASH = '2b7f6edb06ee20c52401b3d8f0e872b0ec08e8f38170243952c7d2cc33f2e0f6'
COUNTS_HASH = 'd2060f953e850234e8b953f1af426a3b611e3b8dbec58de3b5eb8fbb31f7a709'
AGE_BANDS = ((21, 31), (31, 41), (41, 61), (61, 87))
AGE_LABELS = ('21–30', '31–40', '41–60', '≥61')
CATEGORY_LABELS = ('0_to_30', '30_to_80', 'ge80')
THRESHOLDS = (30., 80.)
SEED = 20261026
REPLICATES = 2000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_counts(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 27 or any(r['source_id'] != 'S83' for r in rows):
        raise ValueError('require registered S83 nine-age three-category table')
    seen = set()
    for r in rows:
        key = (r['age_group_raw'], r['antibody_category'])
        if key in seen or r['antibody_category'] not in CATEGORY_LABELS:
            raise ValueError('duplicate age/category or unknown category')
        seen.add(key)
        n, y = int(r['tested']), int(r['positive'])
        if n <= 0 or not 0 <= y <= n:
            raise ValueError('invalid integer denominator or count')
    for label in {r['age_group_raw'] for r in rows}:
        group = [r for r in rows if r['age_group_raw'] == label]
        if len(group) != 3 or len({r['tested'] for r in group}) != 1:
            raise ValueError('three categories must share one denominator')
        if sum(int(r['positive']) for r in group) != int(group[0]['tested']):
            raise ValueError('category counts do not close')
    counts = []
    for label, (lo, hi) in zip(AGE_LABELS, AGE_BANDS):
        group = {r['antibody_category']: r for r in rows if r['age_group_raw'] == label}
        if set(group) != set(CATEGORY_LABELS):
            raise ValueError('missing prespecified adult age band')
        if any((int(r['age_start_years']), int(r['age_end_years']) + 1) != (lo, hi)
               for r in group.values()):
            raise ValueError('registered age limits changed')
        counts.append([int(group[k]['positive']) for k in CATEGORY_LABELS])
    return np.array(counts, dtype=int)


def ordered_probabilities(parameters, rates, low, high):
    q30, q80 = [finite_exceedance(parameters, t, rates, low, high) for t in THRESHOLDS]
    q = np.column_stack((1 - q30, q30 - q80, q80))
    if not np.isfinite(q).all() or (q < -1e-12).any() or not np.allclose(q.sum(1), 1, rtol=0, atol=1e-12):
        raise ArithmeticError('invalid ordered anti-PT probabilities')
    return np.maximum(q, 0)


def run(args):
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        raise ValueError('use an empty external output directory')
    if digest(args.joint_csv) != JOINT_HASH or digest(args.counts) != COUNTS_HASH:
        raise ValueError('fixed S99 joint parameters or registered S83 counts changed')
    with args.joint_csv.open() as handle:
        records = list(csv.DictReader(handle))
    p = validate_parameters({k: [float(r[k]) for r in records] for k in FIELDS})
    if len(records) != 3000:
        raise ValueError('require original paired 3000-row source distribution')
    y = load_counts(args.counts)
    source_files = [Path(__file__), Path(__file__).with_name('ch4_ecdc_empirical_compatibility.py'),
                    Path(__file__).with_name('ch4_ecdc_pertussis_kernel.py')]
    evidence_files = [args.evidence_dir / 'PMC4181022.html',
                      args.evidence_dir / 'Xu2011_method_validation_publisher.html']
    note = ROOT / 'notes/ch4_second_kernel_dataset_review_20261026.md'
    paths = [args.joint_csv, args.counts, *source_files, *evidence_files, note]
    hashes = {str(path.resolve()): digest(path) for path in paths}
    out.mkdir(parents=True, exist_ok=True)
    for name, files in [('code', source_files), ('inputs', [args.joint_csv, args.counts]),
                        ('evidence', [*evidence_files, note])]:
        (out / name).mkdir()
        for source in files:
            shutil.copy2(source, out / name / source.name)
    plan = dict(protocol_version='S83_fixed_nominal_antipt_compatibility_v1',
                status='prespecified_before_probability_evaluation', source_id='S83',
                thresholds_IU_per_ml=THRESHOLDS, measurement_mapping='y=x; no fitted assay scale',
                raw_categories=CATEGORY_LABELS,
                continuous_categories=['<30', '[30,80)', '>=80'],
                boundary_note='raw Table 1 boundary labels retained; continuous kernel has zero boundary mass',
                age_labels=AGE_LABELS, age_intervals=AGE_BANDS,
                oldest_band_basis='original Results sample range 0-86; uniform [61,87) is structural assumption',
                age_modes=['uniform', 'lower_endpoint', 'upper_endpoint'],
                endpoint_note='upper is limiting right boundary of attained age bin, not observed exact maximum',
                age_endpoint_scenarios_are_not_CI=True,
                log_kappa_range=[-14, 14], primary_grid_points=5601,
                sensitivity_grid_points=2801, sensitivity_grid='every second primary-grid point',
                branches=['full_log_grid', 'kappa_at_most_one'],
                seed=SEED, bootstrap_replicates=REPLICATES,
                bootstrap='parametric multinomial; refit each replicate on its scenario grid',
                source_parameter_rows=len(records), observed_counts=y.tolist(), tested=int(y.sum()),
                input_code_evidence_sha256=hashes,
                assumptions=['fixed ECDC paired response distribution; no source hyperparameter propagation',
                             'last event replaces past response; constant event intensity since birth',
                             'no-event background below 30; no vaccine antibody contribution',
                             'no study-wide recent vaccination exclusion was established',
                             'independent multinomial sampling; no cluster correction',
                             'nominal WHO/FDA reference continuity does not prove assay equivalence'],
                inference='conditional_response_model_compatibility_not_infection_estimation',
                formal_model_input=False, preserve_S86_main_analysis=True)
    (out / 'run_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    log_rates = np.linspace(-14, 14, 5601)
    rates = np.exp(log_rates)
    summaries, fitted = [], []
    columns = ['age_mode', 'age_group', 'grid_index', 'log_kappa', 'kappa',
               'log_likelihood_unnormalized', 'p_lt30', 'p_30_to_lt80', 'p_ge80']
    with (out / 'full_probability_profiles.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for mode in plan['age_modes']:
            probabilities = []
            for g, (lo, hi) in enumerate(AGE_BANDS):
                if mode == 'lower_endpoint':
                    hi = lo
                elif mode == 'upper_endpoint':
                    lo = hi
                q = ordered_probabilities(p, rates, lo, hi)
                probabilities.append(q)
                ll = np.log(np.maximum(q, np.finfo(float).tiny)) @ y[g]
                writer.writerows(dict(age_mode=mode, age_group=AGE_LABELS[g], grid_index=j,
                                      log_kappa=float(log_rates[j]), kappa=float(rates[j]),
                                      log_likelihood_unnormalized=float(ll[j]),
                                      p_lt30=float(q[j, 0]), p_30_to_lt80=float(q[j, 1]),
                                      p_ge80=float(q[j, 2])) for j in range(len(rates)))
                handle.flush()
            for grid_points, grid in [(5601, np.arange(5601)), (2801, np.arange(0, 5601, 2))]:
                for branch in plan['branches']:
                    selected = grid if branch == 'full_log_grid' else grid[rates[grid] <= 1]
                    q = [k[selected] for k in probabilities]
                    summary, indices, deviances = bootstrap(y, q, np.random.default_rng(SEED), REPLICATES)
                    row = dict(source_id='S83', age_mode=mode, grid_points=grid_points,
                               branch=branch, searched_grid_points=len(selected), tested=int(y.sum()),
                               age_groups=4, **summary,
                               inference='conditional_response_model_compatibility_not_infection_estimation')
                    summaries.append(row)
                    for g, index in enumerate(indices):
                        fitted.append(dict(source_id='S83', age_mode=mode, grid_points=grid_points,
                                           branch=branch, age_group=AGE_LABELS[g], tested=int(y[g].sum()),
                                           diagnostic_kappa=float(rates[selected[index]]),
                                           grid_boundary=bool(index in (0, len(selected) - 1)),
                                           deviance=deviances[g],
                                           **{f'observed_category_{c}': int(y[g, c]) for c in range(3)},
                                           **{f'predicted_category_{c}': float(q[g][index, c] * y[g].sum()) for c in range(3)},
                                           infection_rate_interpretation_supported=False))
                    write_csv(out / 'compatibility.csv', summaries)
                    write_csv(out / 'fitted_category_checks.csv', fitted)
                    print(json.dumps(row), flush=True)
    if any(digest(path) != h for path, h in hashes.items()):
        raise RuntimeError('input, evidence or code changed during frozen execution')
    plan.update(status='completed', output_sha256={f.name: digest(f) for f in out.glob('*.csv')})
    (out / 'metadata.json').write_text(json.dumps(plan, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint-csv', type=Path, required=True)
    parser.add_argument('--counts', type=Path, default=ROOT / 'data/serology/raw_provenance/ch03_web/zhengzhou_serology_2011/aggregate/ch4_zhengzhou_serology_2011.csv')
    parser.add_argument('--evidence-dir', type=Path, default=ROOT / 'data/serology/kinetics/ecdc_s86_compatibility_20261026')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
