from pathlib import Path
from dataclasses import asdict
import argparse,json,hashlib,time
import numpy as np
from uavsim import persistent_facility
from uavsim.core import kinematics
from uavsim.persistent_facility import Config,train,rollout,scripted

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    spec=dict(training_steps=30000,seeds=[801,802,803],evaluation_seeds=list(range(1600000,1600020)),evaluation_seconds=480,
        intervention_seeds=list(range(1700000,1700006)),long_seeds=list(range(1800000,1800005)),long_seconds=1920,
        population=[3,6],couplings=['shared','private','clear'],alphas=[0,1],gamma=.99,short_gamma=.8,
        source_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (persistent_facility,kinematics)},
        training='Single persistent30000-second world per run. No encounter resets, no clock observation. Independent tabularQ, lr.08.',
        scope='Mobile robots with native motion and persistent loading obstruction. Separated lanes and prescribed loading/cleaning rules; no contact mechanics.')
    protocol=a.out/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==spec
    else:protocol.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for n in spec['population']:
        for coupling in spec['couplings']:
            cfg=Config(agents=n,coupling=coupling)
            ref=a.out/f'references_n{n}_{coupling}.json'
            if not ref.exists():ref.write_text(json.dumps({p:[scripted(cfg,s,480,p).metrics() for s in spec['evaluation_seeds']] for p in ('never_clean','threshold')},indent=2),encoding='utf8')
            conditions=[(alpha,.99,True) for alpha in spec['alphas']]
            if coupling=='shared':conditions +=[(0,.8,True),(0,.99,False)]
            for alpha,gamma,activity in conditions:
                for seed in spec['seeds']:
                    key=f'n{n}_{coupling}_alpha{alpha}_gamma{gamma}_activity{int(activity)}_seed{seed}';path=a.out/(key+'.json')
                    if path.exists():assert json.loads(path.read_text())['protocol']==spec;continue
                    start=time.time();q,curve=train(cfg,alpha,gamma,seed,spec['training_steps'],activity)
                    rows=[rollout(cfg,q,s,480,show_activity=activity).metrics() for s in spec['evaluation_seeds']]
                    intervention=[]
                    for s in spec['intervention_seeds']:
                        base=rollout(cfg,q,s,480,show_activity=activity)
                        for i in range(n):
                            alt=rollout(cfg,q,s,480,override=(i,'skip_clean'),show_activity=activity)
                            d=base.total-alt.total
                            intervention.append(dict(seed=s,actor=i,baseline=base.metrics(),without_cleaning=alt.metrics(),own_change=float(d[i]),others_change=float(d.sum()-d[i]),
                                costly_contribution=bool(d[i]<-1e-8 and d.sum()-d[i]>1e-8)))
                    long=[rollout(cfg,q,s,1920,show_activity=activity).metrics() for s in spec['long_seeds']]
                    mixed=[rollout(cfg,q,s,480,override=(0,'never_clean'),show_activity=activity).metrics() for s in spec['evaluation_seeds']]
                    result=dict(protocol=spec,config=asdict(cfg),alpha=alpha,gamma=gamma,show_activity=activity,seed=seed,curve=curve,
                        evaluation=rows,interventions=intervention,long_evaluation=long,replacement=mixed,seconds=time.time()-start)
                    np.save(a.out/(key+'.npy'),q);path.write_text(json.dumps(result,indent=2),encoding='utf8')
                    print(key,round(np.mean([r['team_return'] for r in rows]),1),round(np.mean([sum(r['cleans']) for r in rows]),1),round(time.time()-start,1),flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(models=48,protocol=spec),indent=2),encoding='utf8')

if __name__=='__main__':main()
