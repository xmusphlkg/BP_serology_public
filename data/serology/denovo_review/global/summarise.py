"""Produce one evidence profile for every screened-in report, retaining source sentences."""
import csv
import re
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent

def read(name):
    with (BASE/name).open(newline='') as f:
        return list(csv.DictReader(f))

LOCATIONS = {
    'China':'China|Chinese|Beijing|Guangxi|Tianjin|Henan|Huzhou|Hangzhou|Shenzhen|Shaanxi|Chongqing|Zhejiang|Wuhu',
    'Taiwan':'Taiwan|Taipei', 'India':'India|Indian', 'Turkey':'Turkey|Turkish|Ankara|Edirne|Izmir|Isparta|Manisa',
    'Iran':'Iran|Iranian|Tehran', 'Japan':'Japan|Japanese|Fukuoka|Tokyo','South Korea':'South Korea|Korean|Korea',
    'Mexico':'Mexico|Mexican|México','United States':'United States|Minnesota|Nashville|United States',
    'Germany':'Germany|German','France':'France|French','Spain':'Spain|Spanish|Catalonia|Madrid|Valencia',
    'United Kingdom':'United Kingdom|England|Wales','Belgium':'Belgium|Belgian|Flanders',
    'Australia':'Australia|Australian|NSW','Netherlands':'Netherlands|Dutch','Sweden':'Sweden|Swedish',
    'Finland':'Finland|Finnish','Norway':'Norway|Norwegian','Denmark':'Denmark|Danish','Greece':'Greece|Greek',
    'Poland':'Poland|Polish','Hungary':'Hungary|Hungarian','Austria':'Austria|Austrian','Italy':'Italy|Italian|Siena|Tuscany',
    'Russia':'Russia|Russian|St. Petersburg','Estonia':'Estonia|Estonian','Saudi Arabia':'Saudi','Kenya':'Kenya|Kenyan|Kilifi',
    'Slovenia':'Slovenia|Slovene','Pakistan':'Pakistan|Islamabad','Canada':'Canada|Canadian','South Africa':'South Africa',
    'Czech Republic':'Czech','Tunisia':'Tunis|Tunisia','Cameroon':'Cameroon','Senegal':'Senegal','Croatia':'Croatia',
    'Thailand':'Thailand|Thai','Equatorial Guinea':'Equatorial Guinea','Brazil':'Brazil|Brazilian','Nepal':'Nepal',
    'Madagascar':'Madagascar','New Zealand':'New Zealand','Luxembourg':'Luxembourg','Cambodia':'Cambodia|Cambodian',
    'Laos':'Laos|Lao PDR','Vietnam':'Vietnam','Indonesia':'Indonesia|Indonesian','Colombia':'Colombia','Egypt':'Egypt|Egyptian',
    'Kyrgyzstan':'Kyrgyz','Sri Lanka':'Sri Lanka','Israel':'Israel|Israeli','United Arab Emirates':'United Arab Emirates',
    'Malawi':'Malawi|Malawian','The Gambia':'Gambia|Gambian','Caribbean Netherlands':'Caribbean Netherlands',
}

def locate(title):
    return ' | '.join(c for c,pattern in LOCATIONS.items() if re.search(r'\b(?:'+pattern+r')\b',title,re.I))

def sentences(s):
    s=re.sub(r'\bB\.\s+pertussis','B.\u00a0pertussis',s,flags=re.I)
    return [x.strip().replace('\u00a0',' ') for x in re.split(r'(?<=[.!?]) (?=[A-Z\[(])',s) if x.strip()]

def select(parts,patterns,limit=2):
    ranked=[(sum(w for pat,w in patterns if re.search(pat,s,re.I)),i,s) for i,s in enumerate(parts)]
    chosen=sorted((r for r in ranked if r[0]>1),key=lambda x:(-x[0],x[1]))[:limit]
    return ' '.join(r[2] for r in sorted(chosen,key=lambda x:x[1]))

human=[(r'serum samples|serum specimens|serum banks|biobank|leftover|residual sera|blood bank|blood donors|community|schools?|sampled|random sample|recruited|enrolled|sera were collected|participants aged|serum was collected|cohort',4),
       (r'children|adults|infants|pregnant|persons|subjects|participants',2),(r'\b[0-9][0-9,.]*\s*(children|persons|healthy|women|adults|sera|subjects|samples|workers)',3)]
serum=[(r'anti.?PT|IgG.?PT|PT.?IgG|pertussis toxin|antitoxin|B\.\s?pertussis|pertussis antibod|pertussis IgG|pertussis serop',4),
       (r'ELISA|enzyme.linked|multiplex|agglutin|dried blood|immunoblot',3),(r'cut.?off|threshold|IU/m[Ll]|EU/m[Ll]|ELISA units',3)]
result=[(r'anti.?PT|IgG.?PT|PT.?IgG|pertussis toxin|B\.\s?pertussis|pertussis (?:antibod|serop|infection|exposure|IgG)',3),
        (r'\d\s*(?:%|per cent|percent)|\d\s*/\s*\d+',4),(r'seropositiv|seronegativ|geometric mean|titres|titers|positivity rate|seroincidence',3),
        (r'were (?:positive|negative|seropositive)|had (?:a |an )?(?:titer|titre|concentration)|antibody level',1)]

def main():
    studies={r['record_id']:r for r in read('records.csv')}
    estimates=defaultdict(list)
    for e in read('estimates.csv'): estimates[e['record_id']].append(e)
    out=[]
    for s in read('screening.csv'):
        if s['decision']!='include':continue
        key=s['record_id']; record=studies[key]; es=estimates[key];parts=sentences(record['abstract'])
        sites=list(dict.fromkeys(e['country'] for e in es if e['country']))
        frames=list(dict.fromkeys(e['sampling_frame'] for e in es if e['sampling_frame']))
        cuts=list(dict.fromkeys(' '.join(filter(None,[e['threshold_operator'],e['cutoff'],e['assay_unit']])) for e in es if e['cutoff']))
        numer=sum(bool(e['numerator'] and e['denominator']) for e in es)
        dates=list(dict.fromkeys(e['sampling_period'] for e in es if e['sampling_period']))
        titlelocation=locate(record['title'])
        out.append(dict(record_id=key,title=record['title'],publication_year=record['year'],pmid=record['pmid'],doi=record['doi'],
                        location_in_verified_estimates=' | '.join(sites),geographic_terms_in_title=titlelocation,
                        sampling_period_verified=' | '.join(dates),population_in_verified_estimates=' | '.join(frames),
                        population_and_sample_size_excerpt=select(parts,human),assay_threshold_excerpt=select(parts,serum),
                        thresholds_in_verified_estimates=' | '.join(cuts),pertussis_results_excerpt=select(parts,result),
                        abstract_url=record['abstract_url'],source_level=s['access_level'],verified_estimate_rows=len(es),integer_count_pairs=numer,
                        availability='integer_counts_available' if numer else 'published_estimate_available' if es else 'descriptive/source-text evidence',
                        evidence_locator=' | '.join(dict.fromkeys(e['source_url'] for e in es)) if es else s['abstract_url']))
    with (BASE/'report_evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    print(len(out),'report profiles')

if __name__=='__main__':main()
