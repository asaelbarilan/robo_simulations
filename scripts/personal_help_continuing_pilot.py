from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,time
import numpy as np
from uavsim import personal_help,personal_help_continuing
from uavsim.personal_help import Config
from uavsim.personal_help_continuing import train,evaluate,intervention

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    spec=dict(source_hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (personal_help,personal_help_continuing)},
        seeds=[611,612,613],budgets=[2400,12000],termination_probability=.1,hidden_cap=120,
        evaluation_seeds=list(range(1300000,1300200)),intervention_seeds=list(range(1400000,1400200)),
        motivation='Known finite horizon has backward-induction defection. Add hidden geometric continuation; preserveV1 unchanged.',
        reward='Own material return only. Scripted reciprocal partner explicitly separated from two learners.')
    path=a.out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:path.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for task in ('passage','mapping'):
        for episodes in spec['budgets']:
            variants=[(True,None),(True,'reciprocal')]+([(False,None)] if episodes==12000 else [])
            for memory,partner in variants:
                cfg=Config(task=task,memory=memory)
                for seed in spec['seeds']:
                    key=f'{task}_continuing_memory{int(memory)}_{partner or "selfplay"}_ep{episodes}_seed{seed}';path=a.out/(key+'.json')
                    if path.exists():assert json.loads(path.read_text())['protocol']==spec;continue
                    start=time.time();q,curve=train(cfg,seed,episodes,partner)
                    rows=evaluate(cfg,q,spec['evaluation_seeds'],partner)
                    cross={s:evaluate(cfg,q,spec['evaluation_seeds'],s) for s in ('never','always','reciprocal')} if partner is None else {}
                    result=dict(protocol=spec,config=asdict(cfg),partner=partner,training_seed=seed,episodes=episodes,curve=curve,evaluation=rows,
                        intervention=intervention(cfg,q,spec['intervention_seeds'],partner),cross_partner=cross,seconds=time.time()-start)
                    np.save(a.out/(key+'.npy'),q);path.write_text(json.dumps(result,indent=2),encoding='utf8')
                    print(key,round(np.mean([r['help_rate'] for r in rows]),3),round(time.time()-start,1),flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(models=30,protocol=spec),indent=2),encoding='utf8')

if __name__=='__main__':main()
