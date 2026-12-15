"""Deterministic integration of all binary cells; no selective-sample estimates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
R=Path(__file__).resolve().parents[1]
(R/'results').mkdir(exist_ok=True)
C=.12063620953413429

def population(delta,n=20000):
 x=-1+(np.arange(n)+.5)*2/n
 ea=.1+.2*(x+1)/2; eh=.12+.2*(1-(x+1)/2); prior=expit(1.1*x)
 def joint_q(r):
  return ea*eh+r*(np.minimum(ea,eh)-ea*eh) if r>=0 else ea*eh+r*(ea*eh-np.maximum(0,ea+eh-1))
 def prob(ba,bh,q):
  return q if ba and bh else ea-q if ba else eh-q if bh else 1-ea-eh+q
 q0=joint_q(-.65); q1=joint_q(-.65+1.47*delta)
 loss=np.zeros(5)
 total=0.
 for y in (0,1):
  for a in (0,1):
   for h in (0,1):
    py=prior if y else 1-prior
    weight=py*prob(a^y,h^y,q1)
    pa=prior*((1-ea) if a else ea)/(prior*((1-ea) if a else ea)+(1-prior)*(ea if a else 1-ea))
    ph=prior*((1-eh) if h else eh)/(prior*((1-eh) if h else eh)+(1-prior)*(eh if h else 1-eh))
    def post(q):
     num=prior*prob(a^1,h^1,q);den=num+(1-prior)*prob(a,h,q)
     return num/den
    probs=[pa,ph,np.clip(post(q0),.02,.98),np.clip(post(q1),.02,.98),post(q1)]
    for k,p in enumerate(probs):
     p=np.clip(p,1e-15,1-1e-15)
     loss[k]+=np.mean(weight*(-np.log(p if y else 1-p)))
    total+=weight.mean()
 assert abs(total-1)<1e-12
 return dict(magnitude=delta,human_gain=loss[0]-loss[2],ai_gain=loss[1]-loss[2],ai_loss=loss[0],human_loss=loss[1],fusion_loss=loss[2],adapted_fusion_loss=loss[3],joint_entropy=loss[4],oracle_human_gain=loss[0]-loss[4],oracle_ai_gain=loss[1]-loss[4])
rows=[population(d) for d in [0,.25,.5,.75,1]]
pd.DataFrame(rows).to_csv(R/'results/population_gains.csv',index=False)
roots={j:brentq(lambda d:population(d)[j]-C,0,1,xtol=1e-13) for j in ['human_gain','ai_gain']}
err=max(abs(v-population(row['magnitude'],40000)[k]) for row in rows for k,v in row.items())
report=dict(threshold=C,crossing_magnitudes=roots,max_resolution_difference=err,grid_points=20000,comparison_grid_points=40000)
(R/'analysis/population_report.json').write_text(json.dumps(report,indent=2))
pd.DataFrame([population(float(d)) for d in np.linspace(0,1,201)]).to_csv(R/'results/population_curve.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(report)
