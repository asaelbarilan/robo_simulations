from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,time
import numpy as np
from uavsim import charging_game,charging_learning,ball_learning,ball_optimization
from uavsim.core import kinematics
from uavsim.charging_game import ChargingConfig,rollout_script
from uavsim.charging_learning import train,rollout


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--references-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    modules=(charging_game,charging_learning,ball_learning,ball_optimization,kinematics)
    hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    spec=dict(episodes=600,training_seeds=[311,312,313],evaluation_seeds=list(range(1010000,1010050)),
        agents=[3,6],ports=['one','per_agent'],alphas=[0.,.5,1.],source_hashes=hashes,
        algorithm='independent tabular Monte Carlo policy gradient, Adam .03',alpha_learned=False)
    manifest=a.out/'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=spec:raise ValueError('Protocol changed; use a new output directory')
    else:manifest.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for n in spec['agents']:
        for ports in (1,n):
            cfg=ChargingConfig(agents=n,ports=ports);refpath=a.out/f'references_n{n}_p{ports}.json'
            if not refpath.exists():
                refs={str(t):[rollout_script(cfg,s,t).metrics() for s in spec['evaluation_seeds']] for t in (.25,.4,.6,.9,'priority')}
                refpath.write_text(json.dumps(refs,indent=2),encoding='utf8')
                print('references',n,ports,{k:round(float(np.mean([r['team_return'] for r in v])),2) for k,v in refs.items()},flush=True)
            if a.references_only:continue
            for alpha in spec['alphas']:
                for seed in spec['training_seeds']:
                    key=f'charging_n{n}_p{ports}_alpha{alpha:g}_seed{seed}';path=a.out/(key+'.json')
                    if path.exists():
                        saved=json.loads(path.read_text())
                        if saved['protocol']!=spec or not path.with_suffix('.npz').exists():raise ValueError('Invalid saved model')
                        continue
                    start=time.time();q,b,curve=train(cfg,alpha,seed,spec['episodes'])
                    evaluations={}
                    for greedy in (False,True):
                        evaluations['greedy' if greedy else 'stochastic']=[rollout(cfg,q,s,greedy=greedy)[0].metrics() for s in spec['evaluation_seeds']]
                    np.savez(path.with_suffix('.npz'),logits=q,baseline=b)
                    data=dict(key=key,protocol=spec,config=asdict(cfg),alpha=alpha,seed=seed,curve=curve,
                        evaluations=evaluations,seconds=time.time()-start)
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(path)
                    print(key,{k:round(float(np.mean([r['team_return'] for r in v])),2) for k,v in evaluations.items()},flush=True)
    if not a.references_only:(a.out/'complete.json').write_text(json.dumps(dict(models=36,protocol=spec),indent=2),encoding='utf8')


if __name__=='__main__':main()
