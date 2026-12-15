"""Replay deterministic archived streams with the scalar Python kernel.
The identity decorator only disables JIT; the original simulation body is unchanged.
"""
from pathlib import Path
import os, json, warnings, time
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
os.environ['AVIC_OUTPUT_DIR']=str(R/'analysis/replay_runtime')
def identity_jit(*args,**kwargs):
    if args and callable(args[0]):return args[0]
    return lambda f:f
ns={'__name__':'avic_replay','njit':identity_jit,'prange':range}
# Avoid importing Numba so replay uses the transparent scalar reference path.
import ast
src=(R/'analysis/simulator.py').read_text(); tree=ast.parse(src)
for node in tree.body:
    if isinstance(node,ast.Try) and any(isinstance(x,ast.ImportFrom) and x.module=='numba' for x in node.body):
        node.body=[ast.Assign(targets=[ast.Name(id='NUMBA_AVAILABLE',ctx=ast.Store())],value=ast.Constant(True))]
ast.fix_missing_locations(tree)
exec(compile(tree,'AVIC_200k_source.py','exec'),ns)
if not (R/'results/monte_carlo_design_manifest.json').exists():
    raise FileNotFoundError('Full replicate results are required. Run analysis/run_study.py first. For bundled summaries, run analysis/validate_package.py.')
m=json.loads((R/'results/monte_carlo_design_manifest.json').read_text())
ref=ns['reference_summary_numpy'](); c=m['cusum_calibration']
kw=dict(n_events=m['n_events'],change_point=m['change_point'],query_ceiling=m['query_ceiling'],probability_eps=m['probability_clip'],alpha=m['alpha'],c_min=m['operational_threshold'],reference_h=m['reference_h'],reference_a=m['reference_a'],reference_sd_h=m['reference_sd_h'],reference_sd_a=m['reference_sd_a'],cusum_slack=c['cusum_slack'],cusum_threshold=c['cusum_threshold'],rolling_window=m['rolling_window'],naive_z_threshold=m['naive_z_threshold'],restart_every=m['restart_every'],fractions=np.array(m['betting_fractions']))
rows=[]; start=time.time()
with warnings.catch_warnings():
 warnings.simplefilter('ignore',RuntimeWarning)
 for cell in m['experiment_cells']:
    path=next((R/'results').glob('replicate_metrics_'+cell['run_id']+'_*.csv'))
    d=pd.read_csv(path,keep_default_na=False,na_values=[''])
    code=ns['SCENARIO_CODES'][cell['scenario']]; space=ns['stable_namespace'](cell['run_id'])
    for rep in [0,cell['n_reps']//2,cell['n_reps']-1]:
        seed=ns['seed_for'](code,rep,space)
        out=ns['run_kernel'](np.array([seed],dtype=np.uint64),code,**kw,transition=cell['transition'],drift_magnitude=cell['drift_magnitude'],query_floor=cell['query_floor'],mean_delay=cell['mean_delay'])[0]
        expected=d.loc[d.replicate==rep,ns['METRIC_COLUMNS']].to_numpy(dtype=float)[0]
        matches=np.isclose(out,expected,atol=1e-9,rtol=1e-10,equal_nan=True)
        diff=np.abs(out-expected); maximum=float(np.nanmax(diff))
        rows.append(dict(run_id=cell['run_id'],replicate=rep,seed=str(seed),all_metrics_match=bool(matches.all()),max_abs_difference=maximum,mismatched_columns=';'.join(np.array(ns['METRIC_COLUMNS'])[~matches])))
    print(cell['run_id'],rows[-1]['all_metrics_match'],flush=True)
df=pd.DataFrame(rows);df.to_csv(R/'analysis/replayed_streams.csv',index=False)
report={'streams_replayed':len(rows),'metrics_per_stream':len(ns['METRIC_COLUMNS']),'all_match':bool(df.all_metrics_match.all()),'tolerance_atol':1e-9,'tolerance_rtol':1e-10,'largest_absolute_difference':df.max_abs_difference.max(),'reference_summary':ref,'seconds':time.time()-start,'execution':'Original scalar functions, JIT disabled, 3 deterministic indices per cell; not full rerun'}
(R/'analysis/replay_report.json').write_text(json.dumps(report,indent=2))
print(report)
