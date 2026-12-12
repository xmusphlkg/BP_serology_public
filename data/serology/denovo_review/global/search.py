"""Two independent bibliographic searches. Use --refresh only to replace the dated snapshot."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
RAW = BASE / 'raw'
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
NCBI = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
DISEASE = ['pertussis', '"whooping cough"']
SERO = ['seroprevalen*', 'seroepidemiolog*', 'serosurvey*', 'serosurveillance', '"serological survey"',
        '"serologic survey"', '"serum survey"', '"serological surveillance"', '"sero-epidemiological"',
        '"sero-epidemiology"', '"sero-prevalence"', '"population immunity"', '"serological profile"']
POP = ['population*','communit*','healthy','donor*','schoolchildren','school-aged','serobank*','residual']
ANT = ['"antibody levels"','"antibody prevalence"','"pertussis toxin antibodies"','"pertussis toxin IgG"','"anti-PT IgG"']

def joined(terms, pubmed=False):
    return '(' + ' OR '.join(x+'[tiab]' if pubmed else 'TITLE_ABS:'+x for x in terms) + ')'

def query(pm):
    disease = joined(DISEASE,pm)
    if pm:
        disease = '(' + disease + ' OR "Whooping Cough"[MeSH])'
    sero = joined(SERO,pm)
    if pm:
        sero='('+sero+' OR "Seroepidemiologic Studies"[MeSH])'
    return disease+' AND ('+sero+' OR ('+joined(ANT,pm)+' AND '+joined(POP,pm)+'))'

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def get(url, params, name, refresh):
    path=RAW/(name+'.gz')
    if path.exists() and not refresh:
        return gzip.decompress(path.read_bytes())
    for retry in range(5):
        try:
            response=requests.get(url,params=params,timeout=100,headers={'User-Agent':'academic-literature-search/1.0'})
            response.raise_for_status()
            data=response.content
            if data.lstrip().startswith(b'<html'):
                raise RuntimeError('Index returned HTML instead of a bibliographic record')
            path.write_bytes(gzip.compress(data,mtime=0))
            return data
        except (requests.RequestException, RuntimeError):
            if retry==4: raise
            time.sleep(2**retry)

def textnode(node):
    return ' '.join(''.join(node.itertext()).split()) if node is not None else ''

def write(name,rows):
    with (BASE/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def europe(refresh):
    q=query(False)
    cursor='*'
    rows=[]
    page=0
    while True:
        page+=1
        loc=f'europe_pmc_{page:03}.json'
        body=json.loads(get(EPMC,{'query':q,'format':'json','resultType':'core','cursorMark':cursor,'pageSize':200},loc,refresh))
        hits=body['hitCount']
        for r in body['resultList']['result']:
            abstract=BeautifulSoup(r.get('abstractText',''),'html.parser').get_text(' ',strip=True)
            rows.append(dict(index='Europe PMC',index_id=r['source']+':'+r['id'],pmid=r.get('pmid',''),doi=r.get('doi','').lower(),
                             title=BeautifulSoup(r.get('title',''),'html.parser').get_text(' ',strip=True),year=r.get('pubYear',''),pmcid=r.get('pmcid',''),
                             publication_types='|'.join(r.get('pubTypeList',{}).get('pubType',[])),abstract=abstract,
                             abstract_url='https://europepmc.org/article/'+r['source']+'/'+r['id'],raw_page='raw/'+loc+'.gz'))
        if len(rows)>=hits:break
        next_cursor=body.get('nextCursorMark','')
        if not next_cursor or cursor==next_cursor: raise ValueError('Incomplete Europe PMC pagination')
        cursor=next_cursor
    assert len(rows)==hits
    return rows,hits,page

def pubmed(refresh):
    q=query(True)
    info=json.loads(get(NCBI+'esearch.fcgi',{'db':'pubmed','term':q,'retmax':9999,'retmode':'json'},'pubmed_search.json',refresh))['esearchresult']
    ids=info['idlist']; hits=int(info['count'])
    assert len(ids)==hits, 'Split search into pages'
    rows=[]
    for offset in range(0,len(ids),120):
        time.sleep(.4)
        loc=f'pubmed_{1+offset//120:03}.xml'
        tree=ET.fromstring(get(NCBI+'efetch.fcgi',{'db':'pubmed','id':','.join(ids[offset:offset+120]),'retmode':'xml'},loc,refresh))
        for r in tree.findall('PubmedBookArticle/BookDocument'):
            pmid=r.findtext('PMID')
            rows.append(dict(index='PubMed',index_id=pmid,pmid=pmid,doi='',title=textnode(r.find('ArticleTitle')) or textnode(r.find('Book/BookTitle')),
                             year=r.findtext('Book/PubDate/Year') or '',pmcid='',publication_types='Book',abstract=textnode(r.find('Abstract')),
                             abstract_url=f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/',raw_page='raw/'+loc+'.gz'))
        for r in tree.findall('PubmedArticle'):
            pmid=r.findtext('./MedlineCitation/PMID')
            article=r.find('./MedlineCitation/Article')
            links={x.get('IdType'):x.text or '' for x in r.findall('./PubmedData/ArticleIdList/ArticleId')}
            pubdate=article.find('./Journal/JournalIssue/PubDate')
            y=pubdate.findtext('Year') or (pubdate.findtext('MedlineDate') or '')[:4]
            rows.append(dict(index='PubMed',index_id=pmid,pmid=pmid,doi=links.get('doi','').lower(),title=textnode(article.find('ArticleTitle')),
                             year=y,pmcid=links.get('pmc',''),publication_types='|'.join(textnode(x) for x in article.findall('./PublicationTypeList/PublicationType')),
                             abstract=' '.join(textnode(x) for x in article.findall('./Abstract/AbstractText')),
                             abstract_url=f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/',raw_page='raw/'+loc+'.gz'))
    assert set(ids)=={r['pmid'] for r in rows}, 'PubMed efetch incomplete'
    return rows,hits,(len(ids)+119)//120

def merge(rows):
    sets=[]; maps={}
    for r in rows:
        title=re.sub(r'[^a-z0-9]+',' ',r['title'].casefold()).strip()
        keys=[key+':'+val for key,val in [('pmid',r['pmid']),('doi',r['doi'])] if val]
        if title and r['year']: keys.append('title-year:'+r['year']+':'+title)
        if not keys: keys=['index:'+r['index_id']]
        previous={maps[k] for k in keys if k in maps}
        # Distinct PubMed records can have the same title (e.g. errata); keep distinct identifiers.
        if len(previous)>1:
            raise ValueError(f'Conflicting matches for {keys}')
        idx=next(iter(previous),len(sets))
        if idx<len(sets) and r['pmid'] and any(z['pmid'] and z['pmid']!=r['pmid'] for z in sets[idx]):
            idx=len(sets);keys=[k for k in keys if not k.startswith('title-year:')]
        if idx==len(sets): sets.append([])
        sets[idx].append(r)
        for k in keys:maps[k]=idx
    output=[]
    for group in sets:
        best=max(group,key=lambda r:(bool(r['abstract']),r['index']=='PubMed',len(r['abstract'])))
        pmid=next((r['pmid'] for r in group if r['pmid']),'')
        doi=next((r['doi'] for r in group if r['doi']),'')
        key='pmid:'+pmid if pmid else ('doi:'+doi if doi else 'index:'+group[0]['index_id'])
        output.append(dict(record_id=key,pmid=pmid,doi=doi,pmcid=best['pmcid'],title=best['title'],year=best['year'],
                           publication_types='|'.join(dict.fromkeys(t for r in group for t in r['publication_types'].split('|') if t)),
                           sources='|'.join(sorted({r['index'] for r in group})),source_ids='|'.join(r['index']+'/'+r['index_id'] for r in group),
                           abstract=best['abstract'],abstract_url=best['abstract_url'],raw_pages='|'.join(r['raw_page'] for r in group)))
    return sorted(output,key=lambda r:r['record_id'])

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--refresh',action='store_true'); cli.add_argument('--index',choices=['pubmed','europe'])
    args=cli.parse_args(); RAW.mkdir(parents=True,exist_ok=True)
    data=[]; runs=[]
    for label,func in [('PubMed',pubmed),('Europe PMC',europe)]:
        if args.index and args.index!=func.__name__: continue
        rows,hits,pages=func(args.refresh)
        prefix='pubmed' if func==pubmed else 'europe_pmc'
        mtimes=[p.stat().st_mtime for p in RAW.glob(prefix+'*.gz')]
        first,last=[datetime.fromtimestamp(stamp,timezone.utc).isoformat(timespec='seconds') for stamp in (min(mtimes),max(mtimes))]
        data.extend(rows)
        runs.append(dict(database=label,query=query(func==pubmed),date_lower_bound='none',language_limit='none',
                         run_start_utc=first,run_end_utc=last,hits=hits,retrieved=len(rows),result_pages=pages,
                         raw_pages='|'.join(dict.fromkeys(r['raw_page'] for r in rows))))
    if args.index:
        write(args.index+'_run.csv',runs)
    else:
        # Cached replay retains original retrieval times from the platform-specific live runs.
        for row,stem in zip(runs,('pubmed','europe')):
            snap=BASE/(stem+'_run.csv')
            if snap.exists() and not args.refresh:
                prev=next(csv.DictReader(snap.open()))
                assert prev['query']==row['query'] and int(prev['hits'])==row['hits']
                row.update(run_start_utc=prev['run_start_utc'],run_end_utc=prev['run_end_utc'])
        write('search_runs.csv',runs);write('records.csv',merge(data))
    print([(r['database'],r['hits']) for r in runs],flush=True)
