"""Browse the publisher's recent issues and log the public Chinese portal queries."""
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import re
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parent
DAY=datetime.now(timezone.utc).date().isoformat()
CATALOG="https://zhyfyxzz.yiigle.com/gkmc/index.htm"
QUERY="百日咳 血清流行病学"


def csvout(name,rows,fields):
    with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)


def read(url,params=None):
    r=requests.get(url,params=params,timeout=20)
    return r,BeautifulSoup(r.content,"html.parser")


def receipt(src,q,r,s,n,status):
    return dict(source=src,date_utc=DAY,query=q,url=r.url,http=r.status_code,
                title=s.title.get_text(" ",strip=True) if s.title else "",
                records_returned=n,outcome=status,response_sha256=sha256(r.content).hexdigest())


def issue(u):
    r,s=read(u); rows={}
    for a in s.select("a[href]"):
        title=a.get_text("",strip=True)
        url=urljoin(u,a["href"])
        if "百日咳" in title and "/cmaid/" in url:
            key=url.split("/cmaid/",1)[-1].strip("/")
            rows[key]=dict(source="中华预防医学杂志",record_id="cma:"+key,title=title,url=url,issue_url=u)
    return receipt("中华预防医学杂志","2025–2026年官网目录内题名含百日咳",r,s,len(rows),"scanned"),list(rows.values())


def main():
    archive,s=read(CATALOG)
    issues=sorted({urljoin(CATALOG,a["href"]) for a in s.select("a[href]")
                   if re.match(r"202[56]年\d+卷\d+期",a.get_text("",strip=True))})
    logs=[receipt("中华预防医学杂志","2025及2026年已发布的卷期目录",archive,s,len(issues),"issue index")]
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for log,rows in pool.map(issue,issues):
            logs.append(log)
            results.extend(rows)
    for source,url,params in [
        ("万方医学网","https://med.wanfangdata.com.cn/Paper/Search",{"q":QUERY}),
        ("万方数据","https://s.wanfangdata.com.cn/paper",{"q":QUERY}),
        ("知网","https://kns.cnki.net/kns8s/defaultresult/index",{"kw":QUERY}),
        ("中华医学期刊网","https://www.yiigle.com/Search/Search",{"q":QUERY}),
    ]:
        try:
            r,s=read(url,params)
            content=s.get_text(" ",strip=True)
            records={}
            if source=="万方医学网":
                for a in s.select("a[href]"):
                    link=urljoin(url,a["href"])
                    title=a.get_text("",strip=True)
                    if "/paper/detail" in link.lower() and title and "百日咳" in title:
                        records[link]=dict(source=source,record_id="wanfang:"+link.rsplit("=",1)[-1],title=title,url=link,issue_url=r.url)
            status=("partial search results" if records else "human verification" if "人机校验" in content else
                    "access denied" if r.status_code==403 else "no verifiable result IDs in response")
            logs.append(receipt(source,QUERY,r,s,len(records),status))
            results.extend(records.values())
        except requests.RequestException as e:
            logs.append(dict(source=source,date_utc=DAY,query=QUERY,url=url,http="",title="",
                             records_returned="",outcome=type(e).__name__,response_sha256=""))
    csvout("portal_search_log.csv",logs,list(logs[0]))
    csvout("portal_records.csv",results,["source","record_id","title","url","issue_url"])


if __name__=="__main__":
    main()
