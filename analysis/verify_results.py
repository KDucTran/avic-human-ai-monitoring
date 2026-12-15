"""Recompute archived replicate summaries; does not recreate the extended simulator.
Run: python analysis/verify_results.py (from any working directory).
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'
OUT=ROOT/'analysis'
if not (ROOT/'results/monte_carlo_design_manifest.json').exists():
    raise FileNotFoundError('Full replicate results are required. Run analysis/run_study.py first. For bundled summaries, run analysis/validate_package.py.')
manifest=json.loads((D/'monte_carlo_design_manifest.json').read_text())
original=pd.read_csv(D/'monte_carlo_design_summary.csv').set_index('run_id')
z=1.96  # Match the archived Wilson convention.
def wilson(k,n):
    p=k/n; den=1+z*z/n; mid=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,mid-half), min(1.,mid+half)
rows=[]; checks=[]; mismatches=[]; hashes={}
for cell in manifest['experiment_cells']:
    rid=cell['run_id']; paths=list(D.glob('replicate_metrics_'+rid+'_*.csv'))
    assert len(paths)==1
    path=paths[0]; df=pd.read_csv(path,keep_default_na=False,na_values=['']); n=len(df)
    assert n==cell['n_reps'] and not df.replicate.duplicated().any()
    assert set(df.replicate)==set(range(n))
    assert (df.run_id==rid).all() and (df.scenario==cell['scenario']).all()
    for col,key in [('drift_magnitude_config','drift_magnitude'),('transition_config','transition'),('query_floor_config','query_floor'),('mean_delay_config','mean_delay')]:
        assert np.allclose(df[col],cell[key])
    assert np.allclose(df.queries/manifest['n_events'],df.query_rate)
    assert (df.max_weight<=1/cell['query_floor']+1e-10).all()
    assert (df.bound_violation==0).all()
    record={k:cell[k] for k in ['run_id','scenario','experiment_kind','drift_magnitude','transition','query_floor','mean_delay']}
    record['replications']=n
    for col in ['query_rate','queries','max_weight','dr_h','dr_a']:
        source=col if col in df else 'mean_'+col
        record['mean_'+col]=df[source].mean()
    record['bound_violations']=int(df.bound_violation.sum())
    for method,pre in [('avic',''),('cusum','cusum_'),('naive','naive_')]:
        alarm=df[pre+'event_alarm']; det=df[pre+'detected_after_change']; fa=df[pre+'false_alarm']
        expected_fa=alarm.notna() if cell['scenario']=='null' else alarm.lt(manifest['change_point'])
        expected_det=alarm.ge(manifest['change_point']) if cell['scenario']!='null' else pd.Series(False,index=df.index)
        assert np.array_equal(fa.astype(bool),expected_fa)
        assert np.array_equal(det.astype(bool),expected_det)
        assert ((fa+det)<=1).all()
        present=alarm.notna()
        assert (df.loc[present,pre+'arrival_alarm']>=alarm[present]).all()
        for flag,label in [(fa,'false_alarm'),(det,'detection')]:
            k=int(flag.sum()); lo,hi=wilson(k,n)
            record[method+'_'+label+'_count']=k
            record[method+'_'+label+'_rate']=k/n
            record[method+'_'+label+'_ci95_low']=lo
            record[method+'_'+label+'_ci95_high']=hi
        hit=det.astype(bool)
        for clock,acol in [('event','event_alarm'),('wall_clock','arrival_alarm')]:
            vals=df[pre+clock+'_delay']
            assert vals[~hit].isna().all()
            assert np.allclose(vals[hit],df.loc[hit,pre+acol]-manifest['change_point'])
            record[method+'_median_'+clock+'_delay']=vals.median() if hit.any() else np.nan
        # Event-horizon restricted mean; all runs without an eligible post-change
        # first alarm (including earlier alarms) receive the 1600-event cap.
        if cell['scenario']!='null':
            record[method+'_restricted_mean_event_delay']=df[pre+'event_delay'].fillna(1600).mean()
            record[method+'_no_alarm_rate']=1-fa.mean()-det.mean()
            eligible=n-int(fa.sum())
            record[method+'_detection_given_no_early_alarm']=det.sum()/eligible if eligible else np.nan
    for col in ['mean_dr_h_pre','mean_dr_h_post','mean_dr_a_pre','mean_dr_a_post']:
        record[col]=df[col].mean()
    for col,val in record.items():
        if col in original.columns and isinstance(val,(int,float,np.number)):
            old=original.loc[rid,col]
            if not (pd.isna(val) and pd.isna(old)) and not np.isclose(val,old,rtol=1e-10,atol=1e-10):
                mismatches.append({'run_id':rid,'column':col,'recomputed':val,'archived':old})
    cp=json.loads(next(D.glob('checkpoint_'+rid+'_*.json')).read_text())
    assert cp['completed_reps']==n and cp['requested_reps']==n
    hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    checks.append({'run_id':rid,'rows':n,'replicate_ids_complete':True,'endpoint_consistency':True})
    rows.append(record)
out=pd.DataFrame(rows)
out.to_csv(OUT/'verified_summary.csv',index=False)
report={'total_replicates':int(out.replications.sum()),'cells':len(rows),'summary_mismatches':mismatches,'checks':checks,'sha256':hashes,'ci_method':'two-sided 95% Wilson','scope':'Independent reaggregation of fully regenerated replicate CSVs. The notebook simulator and seed rule are included; separate checks replay 81 streams in replay_check.py.'}
(OUT/'verification_report.json').write_text(json.dumps(report,indent=2))
assert not mismatches, mismatches
print(json.dumps({'cells':len(rows),'replicates':report['total_replicates'],'mismatches':len(mismatches)}))
print(out[['run_id','avic_detection_rate','avic_median_event_delay','avic_median_wall_clock_delay','avic_restricted_mean_event_delay']].to_string(index=False))
