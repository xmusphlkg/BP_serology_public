#!/usr/bin/env python3
"""Materialize Wu et al. Gaobeidian school/community anti-PT-IgG Table 1 counts."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE_ID='S84'; DEFAULT_OUTPUT=ROOT/'data/tables/ch4_gaobeidian_serology_2012_2013.csv'; URL='https://pmc.ncbi.nlm.nih.gov/articles/PMC9151102/'
FIELDS=['source_id','study_id','location','sample_start_date','sample_end_date','age_group_raw','age_start_years','age_end_years','tested','anti_pt_ge40_positive','anti_pt_gt100_recent_infection','seroprevalence_percent','recent_infection_percent','threshold_definition','assay','source_url','formal_model_input','data_status','notes']
FIELDS += ['seroprevalence_ci95_low_percent','seroprevalence_ci95_high_percent','recent_infection_ci95_low_percent','recent_infection_ci95_high_percent']
AGE_ROWS=[('3–6',3,6,100,6,1,6.00,1.00),('7–11',7,11,201,9,2,4.48,1.00),('12–18',12,18,731,86,32,11.76,4.38),('12–18 secondary schools 1–3',12,18,372,70,30,18.81,8.06),('12–18 secondary schools 4–7',12,18,359,16,2,4.46,0.56),('Total',3,18,1032,101,35,9.79,3.39)]
PUBLISHED_CI = {'3–6': (1.35,10.65,0,2.95), '7–11': (1.62,7.34,0,2.38), '12–18': (9.45,14.09,2.9,5.86), '12–18 secondary schools 1–3': (14.83,22.77,5.29,10.83), '12–18 secondary schools 4–7': (2.32,6.60,0,1.28), 'Total': (7.98,11.6,2.29,4.49)}
def rows():
 out=[]
 for label,a,b,n,p40,p100,r40,r100 in AGE_ROWS:
  out.append(dict(source_id=SOURCE_ID,study_id='wu2014_gaobeidian_serology',location='Gaobeidian, Hebei, China; kindergartens, primary and secondary schools',sample_start_date='2012-10-01',sample_end_date='2013-06-30',age_group_raw=label,age_start_years=a,age_end_years=b,tested=n,anti_pt_ge40_positive=p40,anti_pt_gt100_recent_infection=p100,seroprevalence_percent=r40,recent_infection_percent=r100,threshold_definition='anti-PT-IgG ≥40 IU/mL seroprevalence; >100 IU/mL recent infection',assay='Serion ELISA anti-PT-IgG; WHO 06/140 calibrated',source_url=URL,formal_model_input='false',data_status='external_only',notes='Published Table 1 aggregate; participants with pertussis vaccination in preceding year excluded. School rows are nested within 12–18 and are not additive.'))
 for row in out:
  row.update(dict(zip(FIELDS[-4:], PUBLISHED_CI[row['age_group_raw']])))
 return out
def validate(data):
 if len(data)!=6: raise ValueError('expected six published rows')
 by={r['age_group_raw']:r for r in data}
 for r in data:
  n=int(r['tested']); p=int(r['anti_pt_ge40_positive']); q=int(r['anti_pt_gt100_recent_infection'])
  if not(0<=q<=p<=n): raise ValueError('invalid nested counts')
  if r['formal_model_input']!='false': raise ValueError('formal flag violation')
 if (int(by['Total']['tested']),int(by['Total']['anti_pt_ge40_positive']),int(by['Total']['anti_pt_gt100_recent_infection']))!=(1032,101,35): raise ValueError('published total changed')
 if int(by['12–18 secondary schools 1–3']['tested'])+int(by['12–18 secondary schools 4–7']['tested']) != 731: raise ValueError('school strata do not sum 12–18')
 if len(by)!=len(data): raise ValueError('duplicate source age row')
 for col in ('tested','anti_pt_ge40_positive','anti_pt_gt100_recent_infection'):
  if sum(int(by[a][col]) for a in ('3–6','7–11','12–18'))!=int(by['Total'][col]): raise ValueError(f'age count totals disagree: {col}')
  if sum(int(by[a][col]) for a in ('12–18 secondary schools 1–3','12–18 secondary schools 4–7'))!=int(by['12–18'][col]): raise ValueError(f'nested school counts disagree: {col}')
def write(path):
 d=rows();validate(d);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(d)
 return d
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args(argv);d=write(a.output);print({'source_id':SOURCE_ID,'rows':len(d),'tested':1032,'ge40_positive':101,'gt100_recent_infection':35,'formal_model_input':False});return 0
if __name__=='__main__': raise SystemExit(main())
