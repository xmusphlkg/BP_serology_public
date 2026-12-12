#!/usr/bin/env python3
"""Materialize He et al. Zhejiang 2020 anti-PT IgG Table 1 counts."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2]); SOURCE_ID='S87'; DEFAULT_OUTPUT=ROOT/'data/tables/ch4_zhejiang_serology_2020.csv'; URL='https://pmc.ncbi.nlm.nih.gov/articles/PMC9581792/'
FIELDS=['source_id','study_id','location','sample_start_date','sample_end_date','age_group_raw','age_start_years','age_end_years','tested','anti_pt_lt5_n','anti_pt_ge20_n','anti_pt_ge80_n','anti_pt_ge100_n','anti_pt_ge20_rate_percent','assay','threshold_definition','source_url','formal_model_input','data_status','notes']
AGE_ROWS=[('<1',0,0,343,30,248,145,119,72.30),('1–2',1,2,529,10,431,158,123,81.44),('3–4',3,4,675,27,457,109,66,67.70),('5–6',5,6,673,275,66,6,3,9.81),('7–9',7,9,472,248,23,0,0,4.87),('10–14',10,14,360,212,17,3,3,4.72),('15–19',15,19,340,184,21,1,0,6.18),('20–29',20,29,356,221,23,1,1,6.46),('30–39',30,39,355,202,20,0,0,5.63),('40–59',40,59,356,169,24,4,4,6.74),('Total',0,59,4459,1578,1329,427,319,29.80)]
def rows():
 return [dict(source_id=SOURCE_ID,study_id='he2022_zhejiang_serology',location='Zhejiang Province, China; all 11 cities',sample_start_date='2020-01-01',sample_end_date='2020-12-31',age_group_raw=l,age_start_years=a,age_end_years=b,tested=n,anti_pt_lt5_n=lt5,anti_pt_ge20_n=ge20,anti_pt_ge80_n=ge80,anti_pt_ge100_n=ge100,anti_pt_ge20_rate_percent=rate,assay='ELISA anti-PT-IgG; IU/mL',threshold_definition='<5 IU/mL undetectable; ≥20 IU/mL seropositive; ≥80 and ≥100 IU/mL are antibody thresholds; the study considers ≥80 an indicator of recent infection only if no pertussis vaccine was received in the preceding year; these counts are not stratified by recent vaccination',source_url=URL,formal_model_input='false',data_status='external_only',notes='Published Table 1 age rows; 2020 Zhejiang cross-sectional serosurvey; no individual records retained.') for l,a,b,n,lt5,ge20,ge80,ge100,rate in AGE_ROWS]
def validate(d):
 if len(d)!=11: raise ValueError('expected 10 age rows plus total')
 for r in d:
  n=int(r['tested']); lt5=int(r['anti_pt_lt5_n']); ge20=int(r['anti_pt_ge20_n']); ge80=int(r['anti_pt_ge80_n']); ge100=int(r['anti_pt_ge100_n'])
  if lt5+ge20>n or not(0<=ge100<=ge80<=ge20<=n): raise ValueError(f'invalid nested counts {r["age_group_raw"]}')
  if r['formal_model_input']!='false': raise ValueError('formal flag')
 t=d[-1]
 if tuple(int(t[k]) for k in ('tested','anti_pt_ge20_n','anti_pt_ge80_n','anti_pt_ge100_n'))!=(4459,1329,427,319): raise ValueError('published total changed')
 if sum(int(r['tested']) for r in d[:-1])!=4459: raise ValueError('age totals')
 expected_age_sums={'tested':4459,'anti_pt_lt5_n':1578,'anti_pt_ge20_n':1330,'anti_pt_ge80_n':427,'anti_pt_ge100_n':319}
 for field,expected in expected_age_sums.items():
  if any(not str(r[field]).isdigit() for r in d): raise ValueError(f'noninteger or negative source count: {field}')
  if sum(int(r[field]) for r in d[:-1])!=expected: raise ValueError(f'published age-column sum changed: {field}')
def write(path):
 d=rows();validate(d);path.parent.mkdir(parents=True,exist_ok=True)
 for r in d:
  r['notes'] += ' Source Table 1 internal inconsistency: age >=20 counts sum to 1330, but published Total is 1329; both retained, not corrected. The >=80 and >=100 age totals close. Low-threshold column excluded from joint observation input.'
 with path.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(d)
 return d
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args(argv);d=write(a.output);print({'source_id':SOURCE_ID,'rows':len(d),'tested':4459,'ge20_positive':1329,'ge80_positive':427,'formal_model_input':False});return 0
if __name__=='__main__':raise SystemExit(main())
