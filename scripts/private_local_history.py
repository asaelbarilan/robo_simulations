import hashlib,json
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config
from uavsim.private_local_history import train,rollout

ROOT=Path('examples/private_local_history_v1')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=list(range(1101,1106)),history=[False,True],agents=6,
                  steps=120000,checkpoints=[30000,120000],show_activity=False,
                  observation='own phase/position and public dirt; history adds last own action and dirt trend since last decision',
                  reward='own material only',evaluation_seeds=list(range(2700000,2700005)),evaluation_seconds=1920,
                  exploration='same decay to .05 by step24000 for all budgets',
                  limits='12x larger tabular representation; equal environment budget, not equal visits per state; no identity memory or opponent model',
                  source_hash=hashlib.sha256(Path('src/uavsim/private_local_history.py').read_bytes()).hexdigest())
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    summary=[];cfg=Config(agents=6)
    for history in protocol['history']:
        for seed in protocol['seeds']:
            q,curve,checkpoints=train(cfg,seed,history)
            name=f'history{int(history)}_seed{seed}';ev={}
            for step,policy in checkpoints.items():
                np.save(ROOT/f'{name}_step{step}.npy',policy)
                ev[step]=[rollout(cfg,policy,s,history).metrics() for s in protocol['evaluation_seeds']]
                row=dict(name=name,history=history,seed=seed,step=step,
                         mean_return=float(np.mean([r['team_return'] for r in ev[step]])),
                         mean_cleans=float(np.mean([sum(r['cleans']) for r in ev[step]])))
                summary.append(row);print(json.dumps(row),flush=True)
            (ROOT/f'{name}.json').write_text(json.dumps(dict(seed=seed,history=history,curve=curve,evaluation=ev)))
            (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
