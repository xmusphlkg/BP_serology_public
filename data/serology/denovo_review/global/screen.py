"""Combine the first-pass title assessments, original abstract evidence, and table checks."""
import csv
import re
from collections import Counter
from pathlib import Path

BASE=Path(__file__).resolve().parent

def read(name):
    with (BASE/name).open(newline='') as f:
        return list(csv.DictReader(f))

reason={
    'outside_geography':'The study population is outside the geographic scope of the thesis analysis.',
    'other':'Different pathogen, biological specimen, or endpoint; no original population distribution of human serum antibodies to pertussis identified.',
    'review':'Secondary synthesis, contextual report or commentary; original population serology not established by the indexed report.',
    'vax':'Designed to study vaccine responses or immunogenicity under an intervention, not background antibody prevalence.',
    'clinical':'Case-based, symptomatic, diagnostic or treatment series rather than a serosurvey sampled independently of symptoms.',
    'methods':'Assay validation, modelling, mechanisms, experimental challenge or secondary data analysis; no eligible independent serosurvey established.',
    'linked':'Linked to a fuller or original report from the same survey. Retain citation without double-counting.',
    'unresolved':'Eligibility remains unclear from the available title or abstract; retrieve further original evidence.',
}

def excerpt(row,category):
    sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z\[])',row['abstract'])
    if not sentences or not row['abstract']:return ''
    def score(s):
        markers={
            'survey':r'seropositiv|seronegativ|antibod|anti-PT|seroprevalen|IgG|anti.?tox',
            'other':r'sero|measles|polio|diphtheria|tetanus|hepatitis|immunization|vaccin',
            'review':r'review|literature|studies|objective|article|summari|papers',
            'vax':r'random|dose|booster|administ|immunogeni|vaccin',
            'clinical':r'cough|case|diagnos|symptom|patient|hospitali',
            'methods':r'compar|assay|model|diagnos|kineti|challenge|strain'
        }
        return 3*bool(re.search(markers.get(category,markers['survey']),s,re.I))+2*bool(re.search(r'\d\s*%|\bn\s*=|\d+.*(?:samples|subjects|adults|children)',s,re.I))+bool(re.search(r'pertussis|anti.PT',s,re.I))
    return max(sentences,key=score)[:650]

def main():
    assessments={r['record_id']:r for r in read('title_assessment.csv')}
    extracted={r['record_id'] for r in read('estimates.csv')}
    table_checked={r['record_id'] for r in read('estimates.csv') if r['locator'].startswith('Table')}
    output=[]
    for row in read('records.csv'):
        key=row['record_id']; a=assessments.get(key,{})
        category=a.get('category','unresolved')
        if a and a['assessed_title']!=row['title']:
            raise ValueError('Record changed; review the title: '+key)
        has_abs=bool(row['abstract'])
        level='full_text_table' if key in table_checked else 'abstract' if has_abs else 'title_only'
        xt=excerpt(row,category)
        method='individual title assessment with rule-assisted abstract evidence locator'
        if category == 'outside_geography':
            decision='exclude'; basis=reason[category]
        elif key in extracted:
            decision='include'; basis='Original antibody estimates verified in the cited primary report.'
            method='individual original-report extraction'
        elif category=='verified':
            decision='include'; basis='Primary abstract checked individually.'; method='individual abstract assessment'
        elif category=='linked':
            decision='linked_report';basis=reason[category]
        elif category=='survey':
            identifiable=bool(re.search(r'\d|seropositive|seronegative',row['abstract'],re.I))
            if has_abs and identifiable and re.search(r'pertussis|anti.PT|whooping',row['abstract'],re.I):
                decision='include';basis='Title indicates a human serosurvey; abstract describes pertussis-specific results or sampled participants.'
            else:
                decision='awaiting_source';basis='Title suggests a human serosurvey. Primary study population and its pertussis-specific findings need further verification.'
        elif category=='unresolved':
            decision='awaiting_source';basis=reason[category]
        else:
            decision='exclude';basis=reason[category]
        if key not in assessments:
            method='new retrieval pending individual assessment'
        output.append(dict(record_id=key,title=row['title'],decision=decision,assessment_method=method,access_level=level,
                           reason=a.get('individual_note') or basis,abstract_excerpt=xt,abstract_url=row['abstract_url'],
                           linked_report=a.get('linked_report',''),extracted='yes' if key in extracted else 'no'))
    with (BASE/'screening.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(output[0]),lineterminator='\n');writer.writeheader();writer.writerows(output)
    print(len(output),Counter(r['decision'] for r in output))

if __name__=='__main__': main()
