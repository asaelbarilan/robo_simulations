import json
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config
from uavsim.private_local_history import rollout

ROOT=Path('examples/private_local_history_v1')


def main():
    rows=[];cfg=Config(agents=6)
    for history in (False,True):
        policies=[np.load(ROOT/f'history{int(history)}_seed{s}_step120000.npy') for s in range(1101,1106)]
        for j,q in enumerate(policies):
            mix=np.stack([policies[(j+i)%5][i] for i in range(6)])
            original=[];mixed=[]
            for seed in range(2800000,2800005):
                original.append(rollout(cfg,q,seed,history).metrics())
                mixed.append(rollout(cfg,mix,seed,history).metrics())
            row=dict(history=history,seed=1101+j,original=original,mixed=mixed)
            rows.append(row);print(history,1101+j,'original',np.mean([x['team_return'] for x in original]),'mixed',np.mean([x['team_return'] for x in mixed]),flush=True)
    (ROOT/'mixing.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
