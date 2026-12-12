#!/usr/bin/env python3
"""Extract published rate-only age strata from PM-21 (PMC6282317).

Table 1 reports age-stratum denominators and anti-PT-IgG >=40 IU/mL rates for
484 children with pneumonia in Ji'nan.  It does not provide independent
positive integers.  This extractor therefore leaves ``numerator`` empty and
never reconstructs it from a percentage; the result is an external audit
asset, not a binomial model input.
"""
from __future__ import annotations
import argparse, csv, re, xml.etree.ElementTree as ET
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = Path('/tmp/PMC6282317.xml')
DEFAULT_OUTPUT = ROOT / 'data/tables/ch4_jinan_pneumonia_serology_2014_2015.csv'
DEFAULT_SOURCE_OUTPUT = ROOT / 'data/serology/raw_provenance/ch03_web/jinan_pneumonia_serology_2014_2015/aggregate/ch4_jinan_pneumonia_serology_2014_2015.csv'
SOURCE_ID = 'S66'
FIELDS = ('source_id','study_id','geography','sample_window','table_ref','age_group','sample_n','numerator','denominator','published_percent','published_ci','measure','threshold_unit','antibody_concentration_ci','formal_model_input','notes')
AGE_GROUPS = ('lt6m','6m-3y','3-6y','ge6y')
LABELS = {'<6m':'lt6m','6m-<3y':'6m-3y','3y-<6y':'3-6y','≥6y':'ge6y'}

def clean(s: str) -> str:
    return ''.join(s.replace('\xa0',' ').split()).replace('−','-').replace('–','–')

def text(c: ET.Element) -> str: return clean(''.join(c.itertext()))

def parse_rate(v: str) -> tuple[str,str]:
    m = re.fullmatch(r'([0-9.]+)\(([^)]+)\)', v)
    if not m: raise ValueError(f'cannot parse published rate {v!r}')
    return m.group(1), m.group(2)

def table(path: Path) -> ET.Element:
    root=ET.parse(path).getroot()
    for p in root.findall('.//passage'):
        i={n.attrib.get('key'): n.text or '' for n in p.findall('infon')}
        if i.get('type')=='table' and i.get('id')=='Tab1': return ET.fromstring(i['xml'])
    raise ValueError('Tab1 not found')

def extract_rows(path: Path) -> list[dict[str,str]]:
    out=[]
    for tr in table(path).findall('.//tr'):
        c=[text(x) for x in tr]
        if len(c)<6 or c[0] not in set(LABELS)|{'Total'}: continue
        age='Total' if c[0]=='Total' else LABELS[c[0]]
        pct,ci=parse_rate(c[4])
        out.append({'source_id':SOURCE_ID,'study_id':'jinan_pneumonia_children_2014_2015','geography':"Ji'nan, Shandong, China",'sample_window':'2014-08 to 2015-03','table_ref':'Table 1','age_group':age,'sample_n':c[1],'numerator':'','denominator':c[1],'published_percent':pct,'published_ci':ci,'measure':'anti_pt_IgG_ge40_rate_only','threshold_unit':'anti-PT-IgG >=40 IU/mL','antibody_concentration_ci':c[5],'formal_model_input':'false','notes':'Published rate and denominator only; no independent positive integer; external calibration audit'})
    return out

def validate(rows):
    if [r['age_group'] for r in rows] != [*AGE_GROUPS,'Total']: raise ValueError('age rows/order changed')
    if sum(int(r['sample_n']) for r in rows[:-1]) != 484 or rows[-1]['sample_n']!='484': raise ValueError('denominators do not sum to published 484')
    if any(r['numerator'] for r in rows): raise ValueError('rate-only source must not contain numerator')
    if any(not (0<=float(r['published_percent'])<=100) for r in rows): raise ValueError('invalid rate')
    if any(r['formal_model_input']!='false' for r in rows): raise ValueError('S66 must remain external-only')

def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=DEFAULT_INPUT); p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT); p.add_argument('--source-output',type=Path,default=DEFAULT_SOURCE_OUTPUT); a=p.parse_args(); rows=extract_rows(a.input); validate(rows); write_csv(a.output,rows); write_csv(a.source_output,rows); print({'source_id':SOURCE_ID,'rows':len(rows),'formal_model_input':False}); return 0
if __name__=='__main__': raise SystemExit(main())
