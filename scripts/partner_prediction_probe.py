"""Offline prediction only; no learned policy uses these labels or predictions.

Predict another agent starting maintenance within the next5seconds. Whole source
teams and evaluation worlds held out. Not a model of how partners learn/respond
to an intervention, and not an opponent-aware RL algorithm.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss,roc_auc_score
from uavsim.persistent_facility import Config,World,IDLE,CLEAN,WAIT
from uavsim.private_local_history import History

ROOT=Path('examples/partner_information_v1')


def collect(source,seed):
    q=np.load(f'examples/private_local_history_v1/history1_seed{source}_step120000.npy')
    w=World(Config(agents=6),seed);mem=History(6,True);rng=np.random.default_rng(seed+800000)
    pending=[];events=[]
    for t in range(805):
        obs=w.observations(False);state=mem.encode(obs);ready=w.phase==IDLE
        a=np.argmax(q[np.arange(6),state]+rng.uniform(0,1e-9,(6,3)),axis=1);a[~ready]=WAIT
        if t<800:
            for i in np.flatnonzero(ready):
                counts=np.bincount(np.delete(w.phase,i),minlength=4)
                pending.append((t,int(i),[int(obs[i]),int(a[i]),int(state[i]%12),*counts.tolist()]))
        events.append(ready&(a==CLEAN));mem.start(ready,obs,a);w.step(a)
    events=np.asarray(events)
    rows=[]
    for t,i,features in pending:
        # Exclude the current simultaneous decision; forecast t+1 through t+5.
        y=int(np.any(np.delete(events[t+1:t+6],i,axis=1)))
        rows.append(dict(source=source,world=seed,features=features,label=y))
    return rows


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(source_teams=list(range(1101,1106)),train_worlds=list(range(3100000,3100005)),
                  test_worlds=list(range(3200000,3200005)),seconds=800,horizon=5,
                  split='leave one entire learned team out; test worlds disjoint',
                  predictors=dict(local=[0,1],history=[0,1,2],privileged_phase_counts=[0,1,2,3,4,5,6]),
                  inputs='local observation, chosen own action, optional bounded history; privileged control adds counts of peer phases',
                  target='any other robot starts CLEAN within next5s, excluding current simultaneous step',
                  method='one-hot categorical logistic regression, C=1, max_iter=1000, no model selection',
                  scope='offline prediction diagnostic; frozen learned policies; labels not used to train RL',
                  source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'prediction_protocol.json').write_text(json.dumps(protocol,indent=2))
    data=[]
    for team in protocol['source_teams']:
        for seed in protocol['train_worlds']+protocol['test_worlds']:data+=collect(team,seed)
    (ROOT/'prediction_dataset.json').write_text(json.dumps(data))
    results=[]
    for heldout in protocol['source_teams']:
        tr=[r for r in data if r['source']!=heldout and r['world'] in protocol['train_worlds']]
        te=[r for r in data if r['source']==heldout and r['world'] in protocol['test_worlds']]
        x=np.array([r['features'] for r in tr]);y=np.array([r['label'] for r in tr])
        xt=np.array([r['features'] for r in te]);yt=np.array([r['label'] for r in te])
        for name,cols in dict(prevalence=[],**protocol['predictors']).items():
            if cols:
                model=make_pipeline(OneHotEncoder(handle_unknown='ignore'),LogisticRegression(C=1,max_iter=1000))
                model.fit(x[:,cols],y);p=model.predict_proba(xt[:,cols])[:,1]
                np.savez(ROOT/f'fold{heldout}_{name}.npz',truth=yt,probability=p,coefficients=model[-1].coef_,intercept=model[-1].intercept_)
            else:p=np.full(len(yt),y.mean())
            results.append(dict(heldout=heldout,model=name,n_train=len(y),n_test=len(yt),prevalence=float(yt.mean()),
                                brier=float(np.mean((p-yt)**2)),log_loss=float(log_loss(yt,p,labels=[0,1])),
                                auc=float(roc_auc_score(yt,p)) if len(np.unique(yt))==2 else None))
        print('heldout',heldout,'rows',len(y),len(yt),flush=True)
    (ROOT/'prediction_results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
