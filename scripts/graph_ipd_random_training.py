"""Matched random-partner training control; players retain private-reward learning.

Retain selector objects and updates for matched initialization/execution structure,
but bypass their learned sampling throughout training. Their unused weights must
never be interpreted as a trained matching policy for evaluation.
"""
import json, types, hashlib, traceback
from pathlib import Path
import graph_ipd_original_loop_smoke as h

assert h.PAPER_PILOT and not h.FROZEN and not h.REPLAY
if not h.LONG_RUN:
    suffix='corrected' if h.FIX_LOSS and h.FIX_ORDER else 'original'
    assert (h.FIX_LOSS and h.FIX_ORDER) or not(h.FIX_LOSS or h.FIX_ORDER)
    h.OUT=h.ROOT/f'examples/graph_ipd_random_training_{suffix}_pilot_v1'
original_population=h.runner.set_population
audits=[]

def random_sample(self,state,candidates=None):
    assert candidates is not None and len(candidates)==31
    self.random_matching_calls+=1
    return int(self.rng.choice(candidates))

def populate(config,idx_rep,rng,game,stm):
    start=len(h.Actor.all)
    population,selectors=original_population(config,idx_rep,rng,game,stm)
    actors=h.Actor.all[start:]
    assert len(actors)==64
    for actor in actors[1::2]:
        actor.obj.random_matching_calls=0
        actor.obj.sample_policy=types.MethodType(random_sample,actor.obj)
        audits.append(actor.obj)
    provenance_path=h.OUT/'provenance.json'
    provenance=json.loads(provenance_path.read_text())
    provenance.update(matching_during_training='uniform_random',control_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        random_matching_scope='Selector sample_policy bypassed for every training choice; player updates/material rewards/observations untouched. Selector objects continue updating but their weights are unused; evaluate this population only with mode=random.')
    provenance_path.write_text(json.dumps(provenance,indent=2))
    return population,selectors

h.runner.set_population=populate
try:
    h.main()
    expected=h.ROUNDS if h.LONG_RUN else 1000
    assert all(s.random_matching_calls==expected for s in audits)
    p=h.OUT/'result.json';result=json.loads(p.read_text())
    result['status']='Completed uniform-random-partner training control'
    result['random_matching_calls']=[s.random_matching_calls for s in audits]
    result['evaluation_requirement']='Use mode=random; saved selector weights were never used to choose training partners'
    p.write_text(json.dumps(result,indent=2))
    print('Random training control verified: every selector decision was uniform',flush=True)
except Exception:
    if h.OUT.exists():(h.OUT/'random_control_failure.txt').write_text(traceback.format_exc())
    raise
finally:
    h.runner.set_population=original_population
