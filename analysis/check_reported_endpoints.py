"""Compare included aggregate summaries against numerical endpoints in the manuscript."""
from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parents[1]
s=pd.read_csv(R/'analysis/verified_summary.csv').set_index('run_id')
checks=[]
def check(run,col,expected,atol=1e-10):
 actual=float(s.loc[run,col]);ok=bool(np.isclose(actual,expected,atol=atol,rtol=0));checks.append(dict(run_id=run,metric=col,reported=expected,summary_value=actual,match=ok));assert ok,checks[-1]
for prefix,count in [('avic',0),('cusum',10194),('naive',200000)]:check('primary_null',prefix+'_false_alarm_count',count)
for prefix,rate,early,event,calendar,restricted in [('avic',.712105,0,1429,1442,1467.40),('cusum',.994265,.005735,359,372,369.54),('naive',.00163,.99837,91.5,106.5,1597.55)]:
 for col,v in [('detection_rate',rate),('false_alarm_rate',early),('median_event_delay',event),('median_wall_clock_delay',calendar)]:check('primary_complementarity',prefix+'_'+col,v)
 check('primary_complementarity',prefix+'_restricted_mean_event_delay',restricted,.0051)
for d,ct,rates in [('0p25',[0,0,0],[44.96,39.20,28.68]),('0p5',[0,0,0],[97.56,95.20,83.76]),('0p75',[13,3,0],[99.52,99.28,99.42])]:
 for t,k,p in zip([250,500,1000],ct,rates):
  run=f'drift_d{d}_t{t}';check(run,'avic_detection_count',k);check(run,'cusum_detection_rate',p/100)
for q,ps,ev,cal in [('0p1',[0]*4,[None]*4,[None]*4),('0p25',[70.74,71.6,71.54,71.02],[1429,1425,1435,1429],[1429,1438,1489,1568]),('0p4',[99.96,99.96,100,99.96],[995,993,989,990],[995,1007,1049,1136]),('0p6',[100]*4,[697,700,699,700],[697,715,763,853])]:
 for d,p,e,c in zip([0,7,20,40],ps,ev,cal):
  run=f'query_q{q}_delay{d}';check(run,'avic_detection_rate',p/100)
  if e is not None:check(run,'avic_median_event_delay',e);check(run,'avic_median_wall_clock_delay',c)
(R/'analysis/local_reported_endpoint_checks.json').write_text(json.dumps(checks,indent=2))
print(len(checks),'reported endpoints matched')
