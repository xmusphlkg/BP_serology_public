#!/usr/bin/env python3
"""Register abstract-level public aggregates; no individual observations."""
import csv
import math
from pathlib import Path
from statistics import NormalDist

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
source = ROOT / 'data/serology/raw_provenance/shared_web/beijing_serology_abstracts_20261101/aggregate/pubmed_transcription.csv'
output = ROOT / 'data/tables/ch4_beijing_serology_abstracts.csv'
with source.open(newline='', encoding='utf-8') as stream:
    reader = csv.DictReader(stream)
    fields, rows = reader.fieldnames, list(reader)
assert len(rows) == 12 and all(None not in row for row in rows)
extra = ['wilson_95_lower_percent', 'wilson_95_upper_percent', 'derived_interval_method', 'formal_model_input']
z = NormalDist().inv_cdf(.975)
for row in rows:
    row.update(dict.fromkeys(extra, ''))
    row['formal_model_input'] = 'false'
    if row['numerator'] and row['denominator']:
        k, n = int(row['numerator']), int(row['denominator'])
        assert 0 <= k <= n and n > 0
        p = k/n
        center = (p + z*z/(2*n))/(1+z*z/n)
        radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
        row['wilson_95_lower_percent'] = f'{100*(center-radius):.2f}'
        row['wilson_95_upper_percent'] = f'{100*(center+radius):.2f}'
        row['derived_interval_method'] = 'Wilson 95%; calculated from abstract counts; descriptive within sample'
with output.open('w', newline='', encoding='utf-8') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields+extra, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(rows)} rows, {len(fields)+len(extra)} columns: {output.relative_to(ROOT)}')
