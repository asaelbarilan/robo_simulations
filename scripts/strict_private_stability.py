"""Fixed exploration schedule, continuous training, information/dependency controls."""
import json
import hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from uavsim.persistent_facility import Config, rollout
from uavsim.private_options_continuing import train

ROOT=Path('examples/strict_private_stability_v1')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    specs=[('shared',True),('shared',False),('private',True),('clear',True)]
    protocol=dict(agents=6,seeds=[1001,1002,1003],specs=specs,steps=120000,
                  checkpoints=[30000,60000,120000],exploration_decay_steps=24000,
                  epsilon_floor=.05,gamma=.99,eval_worlds=list(range(2300000,2300005)),
                  eval_seconds=3840,objective='own material reward only',
                  notes='Same persistent training world across checkpoints; no reset, no model selection. Private control retains public activity lamp.',
                  hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                          ['src/uavsim/private_options_continuing.py','src/uavsim/persistent_facility.py']})
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    summaries=[]
    for coupling,activity in specs:
        for seed in protocol['seeds']:
            name=f'{coupling}_activity{int(activity)}_seed{seed}'
            cfg=Config(agents=6,coupling=coupling)
            q,curve,checkpoints=train(cfg,seed,show_activity=activity)
            evaluation={}
            for step,policy in checkpoints.items():
                np.save(ROOT/f'{name}_step{step}.npy',policy)
                if coupling=='shared' and activity and step==30000:
                    old=np.load(Path('examples/strict_private_v1')/f'n6_options_seed{seed}.npy')
                    np.testing.assert_array_equal(old,policy)
                ev=[rollout(cfg,policy,s,protocol['eval_seconds'],show_activity=activity).metrics() for s in protocol['eval_worlds']]
                evaluation[step]=ev
                summary=dict(name=name,step=step,mean_return=float(np.mean([x['team_return'] for x in ev])),
                             mean_cleans=float(np.mean([sum(x['cleans']) for x in ev])))
                summaries.append(summary);print(json.dumps(summary),flush=True)
            (ROOT/f'{name}.json').write_text(json.dumps(dict(config=asdict(cfg),seed=seed,activity=activity,curve=curve,evaluation=evaluation)))
            (ROOT/'summary.json').write_text(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
