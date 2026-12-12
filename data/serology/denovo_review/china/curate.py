"""Transcribe source-specific population survey results from freshly retrieved abstracts."""
import csv
from pathlib import Path
from statistics import NormalDist
from math import sqrt

ROOT=Path(__file__).resolve().parent
with (ROOT/"records.csv").open() as f:
    records={r["source_id"]: r for r in csv.DictReader(f)}
rows=[]


def sample(key,area,period,frame,vaccine="未报告近期接种排除"):
    def estimate(group,antigen,threshold,value,n="",total="",low="",high="",unit="percent",note=""):
        rec=records[key]
        result=dict(record_id="sinomed:"+key,region=area,sampling_period=period,
                    sampling_frame=frame,age_group=group,analyte=antigen,
                    threshold=threshold,vaccine_rule=vaccine,numerator=n,denominator=total,
                    estimate=value,unit=unit,published_lower95=low,published_upper95=high,
                    from_counts_pct="",wilson_lower95_pct="",wilson_upper95_pct="",
                    ascertainment="original abstract",locator=rec["url"],notes=note)
        if n!="" and total!="" and unit=="percent":
            x=int(n); size=int(total); assert 0<=x<=size
            p=x/size; z=NormalDist().inv_cdf(.975); divisor=1+z*z/size
            center=(p+z*z/(2*size))/divisor
            half=z*sqrt(p*(1-p)/size+z*z/(4*size*size))/divisor
            result.update(from_counts_pct=round(100*p,4),wilson_lower95_pct=round(100*max(0,center-half),4),
                          wilson_upper95_pct=round(100*min(1,center+half),4))
        rows.append(result)
    return estimate


pt="anti-PT IgG"
fha="anti-FHA IgG"
pan="百日咳IgG（抗原未明确）"
positive="原研究阳性，界值待核"
e=sample("2026293908","江苏6市","2023–2024","10个年龄组健康人群，随机抽样")
for threshold,value in [("<5 IU/mL","51.19"),("≥20 IU/mL","21.61"),("≥80 IU/mL","6.26")]:
    e("全部",pt,threshold,value,total=2698)
e("全部",pt,"GMC","2.45",total=2698,unit="IU/mL")
ages=["<1","1–2","3–4","5–6","7–9","10–14","15–19","20–29","30–39","≥40"]
for cutoff,values in [("<5","51.06 27.73 40.75 45.07 50.35 53.20 72.06 55.73 57.25 54.45"),
                      ("≥20","22.34 30.91 26.71 19.72 26.57 22.90 10.78 23.94 13.75 17.08"),
                      ("≥80","6.74 8.64 5.48 4.69 10.49 8.08 2.94 9.66 2.60 1.78")]:
    for age,value in zip(ages,values.split(),strict=True):
        e(age+"岁",pt,cutoff+" IU/mL",value)
e=sample("2026293908","江苏6市","2023–2024","分年龄随机抽取健康人群","近期感染定义要求1年内无百日咳疫苗接种史")
e("≥3岁",pt,"≥80 IU/mL","5.93",130,2192)
for age,value in zip(["3–4","5–6","7–9","10–14","15–19","20–29","30–39","40–49","≥50"],
                     "5.19 4.72 10.49 8.08 2.94 9.66 2.60 1.57 1.95".split(),strict=True):
    e(age+"岁",pt,"≥80 IU/mL",value)
e=sample("2026260869","山东6市","2024-11/2024-12","6个年龄组社区居民，分层随机抽样")
e("全部",pt,"原作者近期感染定义，摘要未给界值","4.41",total=1882,low="3.48",high="5.34")
e("6–12岁",pt,"原作者近期感染定义，摘要未给界值","7.21",low="4.43",high="9.98")
e("17–19岁",pt,"原作者近期感染定义，摘要未给界值","1.31",low="0.03",high="2.58")
e=sample("2026214959","北京8区","2024-09/2025-02","10个年龄组健康人群，分层多阶段抽样")
for threshold,value in [("<5 IU/mL","32.06"),("≥5且<40 IU/mL","56.26"),("≥40且<100 IU/mL","9.82"),("≥100 IU/mL","1.86")]:
    e("全部",pt,threshold,value,total=1884)
e("全部",pt,"GMC","9.24",total=1884,unit="IU/mL")
for age,value in zip(["0","1–4","5–9","10–14","15–19","20–24","25–29","30–34","35–39","≥40"],
                     "11.11 25.00 32.32 27.22 32.84 41.50 34.78 36.89 31.88 35.44".split(),strict=True):
    e(age+"岁",pt,"<5 IU/mL",value)
e=sample("2026403142","河南16市31乡镇或街道","2024","常住居民横断面调查","分层分析接种史")
e("全部",pt,"≥20 IU/mL","18.61",total=9233)
e("全部",fha,"≥20 IU/mL","45.42",total=9233)
e("全部","anti-PT IgG和anti-FHA IgG共同达标","两者均≥20 IU/mL","14.52",total=9233,note="原作者称保护率")
e=sample("2024407213","河南","2022–2023","河南常住人口横断面调查","分层分析接种史")
e("全部",pt,"≥20 IU/mL","12.10",total=4810,note="可与2026403142并列；各次年龄构成和调查点位待核")
e=sample("2026299952","河南","2022–2024","健康人群","分层分析接种史")
e("全部",pt,"≥20 IU/mL","16.42",total=18528,note="样本可能与2026403142的2024年河南调查重叠")
e=sample("2026426223","上海","2024-04/2024-11","复旦大学附属妇产科医院孕晚期孕妇")
for threshold,value,n in [("≤40 IU/mL","94.8",527),("<5 IU/mL","25.0",139),(">40 IU/mL","5.2",29),(">100 IU/mL","0.5",3)]:
    e("孕晚期",pt,threshold,value,n,556)
e("有分娩史",pt,">40 IU/mL","6.5",8,123)
e("无分娩史",pt,">40 IU/mL","4.8",21,433)
e=sample("2026168738","陕西10市30监测点","2017","1–14岁健康居民，分层随机抽样")
e("1–14岁",pt,"≥100 IU/mL","0.84",15,1777)
e("1–14岁",pt,"GMC","5.70",total=1777,unit="IU/mL")
e=sample("2026156862","广州增城","2020–2022","全年龄段健康人群，每年随机抽取100名")
e("全部",pt,"<5 IU/mL","53.7",161,300)
e("全部",pt,positive,"2.33",7,300)
e("全部",pt,"GMC","9.19",total=300,low="8.26",high="10.22",unit="IU/mL")
e=sample("2026254968","深圳福田和南山","2023","社区多阶段分层抽样")
e("全部",pt,"≥100 IU/mL","2.20",total=2312)
e("全部",pt,"<5 IU/mL","31.49",total=2312)
e("全部",pt,"GMC","9.84",total=2312,unit="IU/mL")
e("2至<4岁",pt,"GMC","18.74",unit="IU/mL")
e("13至<16岁",pt,"GMC","5.71",unit="IU/mL")
e=sample("2025608271","河北7个地市（县）","2023","分层随机全年龄人群","调查接种史，303/344有DTaP接种记录")
e("全部",pt,"≥40 IU/mL","6.10",21,344)
e("1至<3岁",pt,"≥40 IU/mL","20.83")
e("<1岁",pt,"≥40 IU/mL","12.77")
e=sample("2026427097","吉林省","2024","1–69岁分层多阶段整群随机抽样")
e("1–69岁",pt,positive,"8.73",total=2417)
for age,value in zip(["1至<5","5至<15","15至<30","30–69"],["6.68","10.72","7.16","8.17"],strict=True):
    e(age+"岁",pt,positive,value)
e=sample("2025464368","克拉玛依4区","2022–2023","健康人群方便抽样")
e("全部",pt,"≥5 IU/mL","83.01",total=3508)
e("全部",pt,"≥80 IU/mL","1.77",total=3508)
for age,value in zip(["<2","2–4","5–6","7–12","13–16","17–20","21–30","31–40","41–50",">50"],
                     "0.00 6.86 2.90 1.86 0.19 1.30 0.00 0.00 0.88 0.49".split(),strict=True):
    e(age+"岁",pt,"≥80 IU/mL",value)
e=sample("2025277099","贵阳5个辖区","2023-09/2023-12","接种点按年龄分层随机抽取健康人群","收集接种信息")
e("0至<18岁",fha,"≥20 IU/mL","37.32",total=5822)
e("0至<1岁",fha,"≥20 IU/mL","61.94")
e("4至<5岁",fha,"≥20 IU/mL","15.86")
e=sample("2026382505","佛山南海区","","体检健康儿童，整群抽样","分层分析接种史")
e("0–6岁",pt,"作者定义阳性，不含临界值","12.50",9,72)
e("0–6岁",pt,"作者定义临界阳性","5.56",4,72)
e("0–6岁",pt,"作者定义总阳性，包含临界值","18.06",13,72)
e=sample("2026314187","肇庆市","2020–2023","健康人群分层随机抽样")
e("全部","百日咳杆菌总IgG",positive,"11.39")
e("全部",pt,positive,"1.04")
e=sample("2025433947","绵阳市涪城区","2018","健康人群免疫监测")
e("全部",pan,positive,"6.19",note="不同年份调查，摘要未报分母和界值")
e=sample("2025433947","绵阳市涪城区","2023","健康人群免疫监测")
e("全部",pan,positive,"0.50",note="不同年份调查，摘要未报分母和界值")
e=sample("2026268399","泉州市","2015","健康人群抗体监测")
e("全部","百日咳抗体（抗原及类别未明确）",positive,"14.1",note="同篇分年监测；摘要未报分母和界值")
e=sample("2026268399","泉州市","2023","健康人群抗体监测")
e("全部","百日咳抗体（抗原及类别未明确）",positive,"14.8",note="同篇分年监测；摘要未报分母和界值")
e=sample("2025532079","驻马店2个县区","2024","1–79岁健康居民，分层随机抽样")
e("1–79岁",pan,positive,"17.143",total=630)
e=sample("2021370724","宁波3个区县","2019","9年龄组分层随机抽样")
e("全部",pt,positive,"0.91",total=1206,low="0.45",high="1.63")
e=sample("2015439593","北京9区县","2012","分10年龄组调查常住≥6个月居民","记录接种史")
e("全部",pt,positive,"12.34",265,2147)
e("≥10岁",pt,">100 IU/mL","1.33",20,1504)
e=sample("2021532434","三明梅列区和大田县","2019","社区人群")
e("全部",pt,positive,"10.3",96,932)
e("2岁",pt,positive,"33.9",21,62)
e=sample("2023433475","吉林省","2017–2021","健康人群方便抽样","另按儿童全程接种后间隔分层")
e("2–75岁",pt,"≥100 IU/mL","2.83",total=3893)
e("2–75岁",pt,"<5 IU/mL","38.99",total=3893)
for a,v in zip("2–4 5–6 7–14 15–19 20–29 30–39 40–49 50–75".split(),
               "2.18 4.02 3.15 4.07 3.02 1.94 3.28 1.73".split(),strict=True):
    e(a+"岁",pt,"≥100 IU/mL",v)
e=sample("2022218047","贵州省","2019-06/2021-05","0–7岁儿童","调查免疫史")
for cutoff,value,x in [("≥20 IU/mL","15.27",3738),("5–19 IU/mL","36.06",8829),("<5 IU/mL","48.67",11916)]:
    e("0–7岁","百日咳抗体（抗原未明确）",cutoff,value,x,24483)
e=sample("2021574288","浙江衢州","","按末剂接种后间隔分层抽取的健康儿童","已完成4剂次DTaP，专门研究接种后的抗体变化")
for month,n,total,value in [(1,110,110,"100"),(12,5,33,"15.15"),(24,4,32,"12.50"),(36,4,35,"11.43"),(48,3,36,"8.33"),(60,2,33,"6.06")]:
    e(f"末剂后{month}月",pt,positive,value,n,total,note="接种后时间的专门样本，不代表当地全体儿童")
for year,v in [("2016","20.5"),("2017","16.0"),("2018","11.0")]:
    e=sample("2021570834","天津红桥区",year,"健康人群血清，每年随机抽取200份")
    e("全部",pan,positive,v,total=200)

with (ROOT/"additional_outcomes.tsv").open() as f:
    for data in csv.DictReader(f, delimiter="\t"):
        e=sample(data["source_id"],data["region"],data["period"],data["population"].strip())
        e(data["population"].strip(),data["analyte"],data["criterion"],data["pct"],
          data["positive_n"],data["tested_n"])

with (ROOT/"estimates.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
