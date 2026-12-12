"""Rebuild selected independent primary-source extractions, prioritizing complete count tables."""
import csv
import gzip
import re
from pathlib import Path
from lxml import etree as ET
import requests
from math import sqrt

BASE = Path(__file__).resolve().parent
RECS = {identifier:r for r in csv.DictReader((BASE/'records.csv').open()) for identifier in (r['record_id'],r['pmid'],r['pmcid']) if identifier}
OUT=[]

def table(pmid, number):
    row=RECS[pmid]
    file=BASE/'raw'/f"{row['pmcid']}_table{number}.xml.gz"
    if not file.exists():
        url=f"https://www.ebi.ac.uk/europepmc/webservices/rest/{row['pmcid']}/fullTextXML"
        response=requests.get(url, timeout=60);response.raise_for_status()
        source=ET.fromstring(response.content)
        node=source.xpath('//table-wrap')[number-1]
        file.write_bytes(gzip.compress(ET.tostring(node),mtime=0))
    tree=ET.fromstring(gzip.decompress(file.read_bytes()))
    return [[' '.join(''.join(c.itertext()).split()) for c in r] for r in tree.xpath('.//tr')]

def ci(x,n):
    z=1.959963984540054
    p=x/n
    m=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [round(100*v,4) for v in [m-rad,m+rad]]

def add(pmid,country,period,frame,age,operator,cutoff,unit,vacc,x,n,pct,place,notes='',bounds=('',''),corrected=''):
    record=RECS[pmid]
    url=f"https://pmc.ncbi.nlm.nih.gov/articles/{record['pmcid']}/" if place.startswith(('Table','PMC')) else record['abstract_url']
    if x!='' and n!='':
        wlo,whi=ci(int(x),int(n))
        from_counts=round(100*int(x)/int(n),4)
    else:
        wlo=whi=from_counts=''
    OUT.append(dict(record_id=record['record_id'],country=country,sampling_period=period,sampling_frame=frame,age=age,
                    antigen='anti-PT IgG',threshold_operator=operator,cutoff=cutoff,assay_unit=unit,vaccine_rule=vacc,
                    numerator=x,denominator=n,published_pct=pct,published_lower95=bounds[0],published_upper95=bounds[1],
                    published_corrected_pct=corrected,from_counts_pct=from_counts,wilson_lower95_pct=wlo,wilson_upper95_pct=whi,
                    source_url=url,locator=place,notes=notes))

def europ():
    pmid='34001895'
    countries={}
    for r in table(pmid,1)[2:]:
        name,cc=re.fullmatch(r'(.+) \((.+)\)',r[0]).groups()
        countries[cc]=(name,r[1],r[5]+', '+r[6])
    for r in table(pmid,2)[3:]:
        if len(r)==17: cc=r.pop(0)
        assert len(r)==16
        age,n,_,_,_,raw,adjusted,x=r[:8]
        add(pmid,*countries[cc],age if age!='Total' else '40–59','>=',100,'IU/mL',
            'Age 40–59 selected to reduce booster effects. No individual vaccination information requested.',
            x,n,raw,'Table 2, '+cc+' '+age+'; country frame and period from Table 1',
            'Central multiplex assay. Corrected percentages are a separate original column. Each 40–59 group contains the two age strata; country samples are not a single worldwide denominator.',
            corrected=adjusted.lstrip('b'))

def vietnam():
    pmid='38543859'
    for r in table(pmid,1)[2:]:
        for offset,year,site in [(1,'2017','Nha Trang, household community serum'),(7,'2019','Quang Ngai, household community dried blood spots')]:
            n=r[offset]; age=r[0]
            for j,cut in [(1,62.5),(3,125)]:
                cell=r[offset+j+1]
                values=re.findall(r'\d+(?:\.\d+)?',cell)
                published=values[0] if values else ''
                lo,hi=values[1:3] if len(values)>=3 else ('','')
                add(pmid,'Vietnam',year,site,age,'>=',cut,'IU/mL',
                    'Self-/guardian-reported vaccination. Written records checked for the 2019 surveys where available. Young children included.',
                    r[offset+j],n,published,'Table 1, '+age+' years, '+site.split(',')[0],
                    'Cross-sectional site-year groups. ≥125 is nested in ≥62.5 for each stratum; serum and dried blood spot matrices differ.',
                    bounds=(lo,hi))

def rest():
    pmid='39697324'
    rows=table(pmid,2)
    assert '120 IU/mLn = 120' in rows[0][-2] and '1,500' in rows[0][1]
    add(pmid,'Brazil','2015-05/2018-10','Healthy volunteers at São Paulo University Hospital','4–76','>',120,'IU/mL',
        'Vaccination reported; not all vaccination records could be verified.',120,1500,'','Table 2, high anti-PT group column header',
        'Methods and Results give 2015–2018; Table 1 caption differs. Table 2 defines greater than 120.')
    pmid='27075481'
    add(pmid,'Italy','2012–2013','Serum samples from selected adult age groups','20–39 and ≥60','>=',100,'IU/mL',
        'Not specified in abstract.',32,639,5,'Abstract, Results','Potential overlap in younger ages with 14-country study over 2010–2013.',bounds=(3.3,6.7))
    pmid='24073712'
    add(pmid,'Belgium','2012, second semester','Six centres, anonymized leftover diagnostic samples','20–39','>',100,'IU/mL',
        'Not specified in abstract.',61,1500,4,'Abstract, Methods and Results','Belgian EUPert-LabNet WP6 sample; possible overlap with the 14-country age 20–39 report.')
    pmid='34120372'
    for c,p in [('Hungary',0.2),('Portugal',5.7)]:
        add(pmid,c,'2010–2013','National laboratory residual diagnostic sera','20–39','>=',100,'IU/mL',
            'Individual vaccination not documented in abstract.','','',p,'Abstract, country-specific minimum and maximum',
            'Country denominator unavailable in abstract; 7,903 pertains to all 14 countries. Do not use 7,903 as a country denominator.')
    pmid='28376739'
    rows=table(pmid,2)
    for r in rows[2:4]:
        category=r[0]
        higher=re.search(r'≥\s*([\d.]+)\s*OD',category)
        if not higher: raise ValueError(category)
        for cell,n,age in zip(r[1:],(1999,408,541,509,541),('≥18','18–29','30–44','45–59','≥60')):
            numbers=re.findall(r'\d+(?:\.\d+)?',cell)
            x,pct,lo,hi=numbers[:4]
            add(pmid,'Hungary','', 'Adult primary-care participants',age,'>=',higher[1],'OD units',
                'Vaccination history requested; history incomplete.',x,n,pct,'Table 2, '+category+'; '+age+' years',
                'Optical density categories; do not merge with IU/mL. Parent group contains the age strata.',bounds=(lo,hi))

def other_regions():
    pmid='PMC8039228'
    rows=table(pmid,1)
    rule='Adults; individuals immunocompromised or with recent cough/illness excluded. No individual recent-vaccine exclusion identified.'
    add(pmid,'Saudi Arabia','2018-05/2019-07','Three groups at King Abdulaziz Medical City, Jeddah','≥18','>=',125,'IU/mL',
        rule,42,1200,3.5,'Table 1 header; Results',bounds=(2.5,4.7))
    for r in rows[3:6]:
        group,n=re.match(r'(.+) \(n=(\d+)\)',r[0]).groups()
        add(pmid,'Saudi Arabia','2018-05/2019-07',group,'≥18','>=',125,'IU/mL',rule,r[1].split(' ')[0],n,'',
            'Table 1, participant group: '+group,'The table percentages use the positive column total; within-group percentages are independently reconstructed.')
    pmid='33190665'
    for r in table(pmid,2)[2:]:
        numbers=re.findall(r'\d+(?:\.\d+)?',r[-1])
        if len(numbers)!=5:
            continue
        x,n,pct,lo,hi=numbers
        add(pmid,'Madagascar','2016','Archived sera from a polio serosurvey in five districts',r[0],'category at',100,'IU/mL',
            'Individual vaccination card available only for 229 participants. Recent vaccination can elevate titres.',x,n,pct,
            'Table 2, '+r[0]+'; highest anti-PT category','JATS prints the high category as 100 without an inequality. Preserve this boundary ambiguity.',bounds=(lo,hi))
    pmid='PMC12556008'
    add(pmid,'India','2023','Leftover sera randomly selected from antenatal clinics in six northern states','pregnant participants','>',100,'IU/mL',
        'Current or recent vaccination may account for high titres.','',1695,11,'PMC conference abstract, Methods and Results',
        'Methods use ≥100; Results print >100. Antigen is reported as pertussis IgG and not identified as toxin-only.')
    OUT[-1]['antigen']='Pertussis IgG; antigen unspecified'
    pmid='30778522'
    for site,x,pct,lo,hi in [('Children’s Hospital',112,36.7,31.3,42.1),('Bolikhamxay Province',200,24.6,21.6,27.6)]:
        add(pmid,'Laos','',site,'8–28 months','>=',22,'IU/mL',
            'Three documented pentavalent doses. Threshold marks vaccine- or infection-induced exposure.',
            x,'',pct,'Table 1, Antipertussis, '+site,'Table header gives only the denominator range across assays. Methods report U/mL; table lists IU/mL.',
            bounds=(lo,hi))
    pmid='40266197'
    add(pmid,'Croatia','2020–2023','Cross-sectional pediatric sera in 12 age groups','children and adolescents','>',100,'IU/mL',
        'Includes different national vaccination schedules.','',1314,0.53,'Abstract, Results',
        'Do not infer an exact numerator from the rounded percentage.')

def abstract_results():
    with (BASE/'title_assessment.csv').open() as assessments:
        excluded = {r['record_id'] for r in csv.DictReader(assessments) if r['category'] == 'outside_geography'}
    for r in csv.DictReader((BASE/'abstract_estimates.csv').open()):
        if r['record_id'] in excluded:
            continue
        add(r['record_id'],r['country'],'',r['population'],r['population'],r['threshold_operator'],
            r['cutoff'],r['unit'],'',r['numerator'],r['denominator'],r['published_pct'],
            'Abstract, Methods and Results',bounds=(r['published_lower95'],r['published_upper95']))
        OUT[-1]['antigen']=r['antigen']
        if r['record_id']=='pmid:40006747':
            OUT[-1]['notes']='Published 4.9% and 16/368 differ. Use reported counts for crude reanalysis; retain published percentage.'
        if r['record_id']=='pmid:40645456':
            OUT[-1]['notes']='Paired seroconversion outcome in a household cohort, not a cross-sectional prevalence.'

if __name__=='__main__':
    europ();vietnam();rest();other_regions();abstract_results()
    with (BASE/'estimates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(OUT[0]),lineterminator='\n');writer.writeheader();writer.writerows(OUT)
    print(len(OUT),'source estimates')
