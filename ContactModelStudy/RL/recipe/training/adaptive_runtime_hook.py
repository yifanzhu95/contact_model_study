"""Deployment-copy callback, after each atomic learning commit."""
import json,os
from pathlib import Path
from adaptive_stability import assess
_context=None
_rows=None
def on_commit(runner,record):
    global _context,_rows
    if not os.environ.get('RL_ADAPTIVE_CONTEXT'):return False
    from workspace import write,utc,OUT
    if _context is None:
        _context=json.loads(Path(os.environ['RL_ADAPTIVE_CONTEXT']).read_text())
        p=Path(_context['history']);_rows={int(k):v for k,v in json.loads(p.read_text()).items()} if p.exists() else {}
    u=record['completed_updates'];b=record['committed_episode_batch']
    _rows[u]=dict(episodes=b['episodes'],arrivals=b['arrivals'],return_sum=b['return_sum'])
    stop=Path(os.environ.get('RL_STOP_FILE',str(OUT/'STOP'))).exists()
    if u%50==0 or u==_context['chunk_target'] or stop:
        review=assess(_rows,u,_context['phase'],_context['semantic_start'])
        write(_context['history'],_rows)
        write(runner.output/'adaptive_review.json',dict(UTC=utc(),run_id=_context['run_id'],**review,
            interrupted_for_budget=stop,source='all completed committed episodes including ordinary failures'))
        return review['plateau'] or stop
    return False
