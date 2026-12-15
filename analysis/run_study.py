"""Regenerate the 525,000-stream study; disable progress UI and assert all cells finish."""
from pathlib import Path
import os,json
os.environ.setdefault('AVIC_OUTPUT_DIR',str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('AVIC_NUMBA_THREADS','8')
import simulator as s
# Progress rendering is unrelated to simulation and unnecessary in batch execution.
s.tqdm=lambda iterable,**kwargs: iterable
s.main()
for cell in s.build_experiment_specs():
 path=next(s.RESULT_DIR.glob('replicate_metrics_'+cell['run_id']+'_*.csv'))
 assert s.completed_rows(path)==cell['n_reps'],(cell['run_id'],s.completed_rows(path))
print('COMPLETE: 525000 streams; every cell count checked.',flush=True)
