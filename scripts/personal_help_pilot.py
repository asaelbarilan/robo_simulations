"""Predeclared personal-return-only pilot. No selection on evaluation data."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,time
import numpy as np
from uavsim import personal_help
from uavsim.personal_help import Config,train,evaluate,intervention

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    source=hashlib.sha256(Path(personal_help.__file__).read_bytes()).hexdigest()
    spec=dict(source_sha256=source,training_seeds=[511,512,513],episodes=2400,
        evaluation_seeds=list(range(1100000,1100100)),intervention_seeds=list(range(1200000,1200100)),
        single_episodes=28800,reason='Equal opportunity count:2400x12 versus28800x1; not equal optimizer updates.',
        reward='Own material return only; no reward sharing or joint parameter update',
        geometry='Cached deterministic native3D options; abstract task outcomes, not collision/SLAM simulation')
    protocol=a.out/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==spec
    else:protocol.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for task in ('passage','mapping'):
        configs=[(Config(task=task,condition=c),None) for c in ('repeated','single','independent')]
        configs += [(Config(task=task,memory=False),None),(Config(task=task),'reciprocal')]
        for cfg,partner in configs:
            for seed in spec['training_seeds']:
                key=f'{task}_{cfg.condition}_memory{int(cfg.memory)}_{partner or "selfplay"}_seed{seed}'
                path=a.out/(key+'.json')
                if path.exists():
                    old=json.loads(path.read_text());assert old['protocol']==spec;continue
                start=time.time();episodes=spec['single_episodes'] if cfg.condition=='single' else spec['episodes']
                q,curve=train(cfg,seed,episodes,partner)
                rows=evaluate(cfg,q,spec['evaluation_seeds'],partner)
                cross={s:evaluate(cfg,q,spec['evaluation_seeds'],s) for s in ('never','always','reciprocal')} if partner is None and cfg.condition=='repeated' else {}
                result=dict(protocol=spec,config=asdict(cfg),partner=partner,training_seed=seed,episodes=episodes,
                    curve=curve,evaluation=rows,intervention=intervention(cfg,q,spec['intervention_seeds'],partner),cross_partner=cross,seconds=time.time()-start)
                np.save(a.out/(key+'.npy'),q);path.write_text(json.dumps(result,indent=2),encoding='utf8')
                print(key,round(np.mean([r['help_rate'] for r in rows]),3),round(time.time()-start,1),flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(models=30,protocol=spec),indent=2),encoding='utf8')

if __name__=='__main__':main()
