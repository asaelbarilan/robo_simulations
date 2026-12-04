from pathlib import Path
from dataclasses import asdict,replace
import argparse,hashlib,json,time
import numpy as np
from uavsim.ball_relay import BallConfig,run_script
from uavsim.ball_learning import train,rollout,STATES


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=600);p.add_argument('--seeds',type=int,nargs='+',default=[111,112,113])
    p.add_argument('--budgets',type=float,nargs='+',default=[6.,18.]);p.add_argument('--eval-count',type=int,default=100)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.time()
    from uavsim import ball_relay,ball_learning
    hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in [ball_relay,ball_learning]}
    keys=[]
    for budget in a.budgets:
        cfg=BallConfig(movement_budget=budget)
        for alpha in (0.,.5,1.):
            for seed in a.seeds:
                key=f'ball_budget{budget:g}_alpha{alpha:g}_seed{seed}';path=a.out/(key+'.json')
                keys.append(key)
                if path.exists():
                    old=json.loads(path.read_text());assert old['source_hashes']==hashes and old['episodes']==a.episodes
                    assert len(old['evaluation'])==a.eval_count and old['config']==asdict(cfg)
                    continue
                logits,baseline,curve=train(cfg,alpha,seed,a.episodes)
                np.savez(a.out/(key+'.npz'),logits=logits,baseline=baseline)
                evaluation=[];no_pass=[]
                for es in range(970000,970000+a.eval_count):
                    w,_=rollout(cfg,logits,es);evaluation.append(w.metrics())
                    w,_=rollout(replace(cfg,passing_enabled=False),logits,es);no_pass.append(w.metrics())
                data=dict(key=key,config=asdict(cfg),alpha=alpha,training_seed=seed,episodes=a.episodes,
                    source_hashes=hashes,curve=curve,evaluation=evaluation,no_pass=no_pass)
                path.write_text(json.dumps(data,indent=2),encoding='utf8')
                print(key,'goals=',round(np.mean([r['goal'] for r in evaluation]),3),
                      'return=',round(np.mean([r['team_return'] for r in evaluation]),3),flush=True)
        refs={}
        for kind in ('relay','solo'):
            refs[kind]=[run_script(cfg,es,kind).metrics() for es in range(970000,970000+a.eval_count)]
        refs['uniform_random']=[rollout(cfg,np.zeros((3,STATES,4)),es,greedy=False)[0].metrics()
            for es in range(970000,970000+a.eval_count)]
        (a.out/f'references_budget{budget:g}.json').write_text(json.dumps(refs,indent=2),encoding='utf8')
    (a.out/'manifest.json').write_text(json.dumps(dict(models=len(keys),keys=keys,episodes=a.episodes,
        training_seeds=a.seeds,evaluation_seeds=list(range(970000,970000+a.eval_count)),
        source_hashes=hashes,algorithm='independent tabular Monte Carlo policy gradient',
        alpha_learned=False,seconds=time.time()-started),indent=2),encoding='utf8')

if __name__=='__main__':main()
