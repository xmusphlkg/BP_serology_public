#!/usr/bin/env python3
"""Validate He et al. 2014 Zhejiang anti-PT IgG >=80 Table 1 counts."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2]); SOURCE_ID='S85'; DEFAULT_OUTPUT=ROOT/'data/tables/ch4_zhejiang_serology_2014.csv'; URL='https://pmc.ncbi.nlm.nih.gov/articles/PMC4880341/'
FIELDS=['source_id','study_id','location','sample_start_date','sample_end_date','age_group_raw','age_start_years','age_end_years','tested','anti_pt_threshold_value','anti_pt_threshold_unit','anti_pt_threshold_operator','sample_date_precision','anti_pt_positive_n','published_rate_percent','assay','source_url','formal_model_input','data_status','notes']
AGE_ROWS=[('3',3,3,185,7,3.78),('4–5',4,5,205,8,3.90),('6–7',6,7,190,15,7.89),('8–10',8,10,195,18,9.23),('11–15',11,15,184,26,14.13),('16–25',16,25,189,23,12.17),('26–35',26,35,181,19,10.50),('36–59',36,59,192,22,11.46),('≥60',60,'',186,31,16.67),('Total',3,'',1707,169,9.90)]
def rows():
 return [dict(source_id=SOURCE_ID,study_id='he2016_zhejiang_serology',location='Zhejiang Province, China; six counties',sample_start_date='2014-09-01',sample_end_date='2014-10-31',age_group_raw=l,age_start_years=a,age_end_years=b,tested=n,anti_pt_threshold_value=80,anti_pt_threshold_unit='FDA-U/mL',anti_pt_threshold_operator='>=',sample_date_precision='month; date fields are calendar bounds',anti_pt_positive_n=p,published_rate_percent=r,assay='ELISA anti-PT-IgG; FDA-U/mL',source_url=URL,formal_model_input='false',data_status='external_only',notes='Table 1 labels threshold ≥80 FDA-U/mL; abstract methods says >80, so endpoint allocation is unresolved. Abstract says seropositive ≥30 but laboratory methods says >30. No vaccination within one year is an interpretation condition; analysis limited to age ≥3 and no individual exclusion of all recently vaccinated subjects is documented. No individual records retained.') for l,a,b,n,p,r in AGE_ROWS]
def validate(d):
 if len(d)!=10: raise ValueError('expected 10 rows')
 if sum(int(x['tested']) for x in d[:-1])!=1707 or sum(int(x['anti_pt_positive_n']) for x in d[:-1])!=169: raise ValueError('age sums changed')
 t=d[-1]
 if (int(t['tested']),int(t['anti_pt_positive_n']))!=(1707,169): raise ValueError('total changed')
 if any(x['formal_model_input']!='false' or int(x['anti_pt_positive_n'])>int(x['tested']) for x in d): raise ValueError('invalid flags/counts')
 if any(x['anti_pt_threshold_unit']!='FDA-U/mL' or x['anti_pt_threshold_operator']!='>=' or int(x['anti_pt_threshold_value'])!=80 for x in d): raise ValueError('original threshold definition changed')
 if any(x['age_end_years']!='' for x in d if x['age_group_raw'] in ('≥60','Total')): raise ValueError('open age group must not be truncated')
def write(path):
 d=rows();validate(d);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(d)
 return d
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args(argv);d=write(a.output);print({'source_id':SOURCE_ID,'rows':len(d),'tested':1707,'positive':169,'formal_model_input':False});return 0
if __name__=='__main__':raise SystemExit(main())
