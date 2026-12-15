from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
c=pd.read_csv(R/'results/population_curve.csv')
fig,ax=plt.subplots(figsize=(7.4,4.2))
ax.plot(c.magnitude,c.human_gain,label='Human increment',color='#126782',lw=2)
ax.plot(c.magnitude,c.ai_gain,label='AI increment',color='#ca6702',lw=2)
ax.axhline(.12063620953413429,color='#333333',ls='--',label='Minimum useful gain')
for x in [.289866107109,.457934336261]:ax.axvline(x,color='#777777',alpha=.5,ls=':')
ax.set(xlabel='Completed drift magnitude',ylabel='Expected log-score gain (nats)')
ax.legend(frameon=False);ax.grid(alpha=.15);fig.tight_layout()
fig.savefig(R/'figures/population_gains.pdf');plt.close(fig)
s=pd.read_csv(R/'results/monte_carlo_design_summary.csv')
q=s[s.experiment_kind=='query_delay']
fig,axs=plt.subplots(1,2,figsize=(10,4))
for d,group in q.groupby('mean_delay'):
 group=group.sort_values('query_floor')
 axs[0].plot(group.query_floor,100*group.avic_detection_rate,'o-',label=f'Mean delay {d:g}')
 axs[1].plot(group.query_floor,group.avic_median_wall_clock_delay,'o-',label=f'Mean delay {d:g}')
for ax in axs:ax.set_xlabel('Randomized query floor');ax.grid(alpha=.15)
axs[0].set_ylabel('Detection by event horizon (%)');axs[0].set_ylim(-3,104)
axs[1].set_ylabel('Calendar delay among detections')
axs[0].legend(frameon=False,fontsize=8);fig.tight_layout()
fig.savefig(R/'figures/verified_query_sensitivity.pdf');plt.close(fig)
d=pd.read_csv(next((R/'results').glob('replicate_metrics_primary_complementarity_*.csv')))
fig,ax=plt.subplots(figsize=(7.4,4.3))
for col,label,color in [('event_alarm','AVIC','#126782'),('cusum_event_alarm','CUSUM','#ca6702'),('naive_event_alarm','Repeated rolling test','#777777')]:
 events=d[col].dropna().astype(int).to_numpy();curve=np.bincount(events,minlength=3000).cumsum()/len(d)
 ax.plot(np.arange(3000),curve,label=label,color=color,lw=2)
ax.axvline(1400,ls='--',color='#444444',label='Change onset')
ax.set(xlabel='Event index',ylabel='Fraction of all streams with a first alarm',ylim=(-.02,1.03))
ax.legend(frameon=False);ax.grid(alpha=.15);fig.tight_layout()
fig.savefig(R/'figures/primary_cumulative_detection.pdf');plt.close(fig)
print('3 vector figures generated')
