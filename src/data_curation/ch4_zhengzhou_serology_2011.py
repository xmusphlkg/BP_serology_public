#!/usr/bin/env python3
"""Materialize Xu et al. 2011 Zhengzhou anti-PT-IgG Table 1 counts."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE_ID='S83'
DEFAULT_OUTPUT=ROOT/'data/tables/ch4_zhengzhou_serology_2011.csv'
URL='https://pmc.ncbi.nlm.nih.gov/articles/PMC4181022/'
FIELDS=['source_id','study_id','location','sample_start_date','sample_end_date','age_group_raw','age_start_years','age_end_years','tested','antibody_category','positive','threshold_definition','assay','source_url','formal_model_input','data_status','notes']
AGE_ROWS=[('<2',0,1,167,(155,12,0)),('2–3',2,3,63,(58,4,1)),('4–6',4,6,105,(101,4,0)),('7–10',7,10,97,(92,4,1)),('11–20',11,20,146,(141,3,2)),('21–30',21,30,130,(121,9,0)),('31–40',31,40,93,(80,12,1)),('41–60',41,60,159,(141,12,6)),('≥61',61,86,120,(118,1,1))]
CATS=[('0–30 IU/mL','anti-PT-IgG 0–30 IU/mL (published Table 1 category; boundary wording retained)','0_to_30'),('30–80 IU/mL','anti-PT-IgG 30–80 IU/mL (published Table 1 category; boundary wording retained)','30_to_80'),('≥80 IU/mL','anti-PT-IgG ≥80 IU/mL; published recent-infection proxy','ge80')]
def rows():
 out=[]
 for label,a,b,n,counts in AGE_ROWS:
  for (cat,definition,code),p in zip(CATS,counts):
   out.append(dict(source_id=SOURCE_ID,study_id='xu2014_zhengzhou_serology',location='Zhengzhou, Henan, China; three clinical/CDC units',sample_start_date='2011-01-01',sample_end_date='2011-12-31',age_group_raw=label,age_start_years=a,age_end_years=b,tested=n,antibody_category=code,positive=p,threshold_definition=definition,assay='ELISA anti-PT-IgG; WHO NIBSC 06/140 calibrated',source_url=URL,formal_model_input='false',data_status='external_only',notes='Published Table 1 aggregate; asymptomatic healthy participants; no individual data retained.'))
 return out
def validate(data):
 if len(data)!=27: raise ValueError('expected 27 rows')
 for label,a,b,n,counts in AGE_ROWS:
  sub=[r for r in data if r['age_group_raw']==label]
  if sum(int(r['positive']) for r in sub)!=n: raise ValueError(f'counts do not sum for {label}')
 if sum(n for _,_,_,n,_ in AGE_ROWS)!=1080: raise ValueError('sample total changed')
 if {c:sum(int(r['positive']) for r in data if r['antibody_category']==c) for c in ('0_to_30','30_to_80','ge80')} != {'0_to_30':1007,'30_to_80':61,'ge80':12}: raise ValueError('published totals changed')
 if any(r['formal_model_input']!='false' for r in data): raise ValueError('formal flag violation')
def write(path):
 d=rows();validate(d);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8',newline='') as f: csv.DictWriter(f,fieldnames=FIELDS).writeheader(); csv.DictWriter(f,fieldnames=FIELDS).writerows(d)
 return d
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args(argv);d=write(a.output);print({'source_id':SOURCE_ID,'rows':len(d),'tested':1080,'ge80_positive':12,'formal_model_input':False});return 0
if __name__=='__main__': raise SystemExit(main())
