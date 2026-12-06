"""Fresh focal learner against frozen versus adapting learned partners.

Exploration-matched frozen-partner control. No prescribed nonhelpful action, peer reward or selection of an exploitative
policy. Every focal identity and seed is reported, regardless of success.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config,rollout
from uavsim.private_partner_exploration import train

ROOT=Path('examples/private_partner_exploration_v1')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=[1001,1002,1003],actors=list(range(6)),steps=30000,
                  modes=['frozen_exploring_partners'],initial_checkpoint=120000,
                  focal_initialization='zero Q; partners retain learned Q',
                  reward='own material only',evaluation_worlds=list(range(2500000,2500005)),
                  evaluation_seconds=1920,selection='all seeds and actor identities, no performance selection',
                  limitation='new persistent adaptation world; not a seamless mid-training replacement',
                  source_hash=hashlib.sha256(Path('src/uavsim/private_partner_exploration.py').read_bytes()).hexdigest())
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    summaries=[];cfg=Config(agents=6)
    for seed in protocol['seeds']:
        original=np.load(Path('examples/strict_private_stability_v1')/f'shared_activity1_seed{seed}_step120000.npy')
        before=[rollout(cfg,original,s,1920).metrics() for s in protocol['evaluation_worlds']]
        for actor in protocol['actors']:
            for mode in protocol['modes']:
                q=original.copy();q[actor]=0
                mask=np.ones(6,dtype=bool) if mode=='adapting_partners' else np.arange(6)==actor
                adapted,curve=train(cfg,seed+2600000+actor*100,q,mask,exploration_mask=np.ones(6,dtype=bool))
                if mode!='adapting_partners':np.testing.assert_array_equal(adapted[~mask],original[~mask])
                after=[rollout(cfg,adapted,s,1920).metrics() for s in protocol['evaluation_worlds']]
                name=f'seed{seed}_actor{actor}_{mode}'
                np.save(ROOT/f'{name}.npy',adapted)
                (ROOT/f'{name}.json').write_text(json.dumps(dict(seed=seed,actor=actor,mode=mode,before=before,after=after,curve=curve)))
                delta=np.mean([np.array(a['material'])-b['material'] for a,b in zip(after,before)],axis=0)
                summary=dict(name=name,seed=seed,actor=actor,mode=mode,own_change=float(delta[actor]),
                             others_change=float(delta.sum()-delta[actor]),
                             before_return=float(np.mean([r['team_return'] for r in before])),
                             after_return=float(np.mean([r['team_return'] for r in after])))
                summaries.append(summary);(ROOT/'summary.json').write_text(json.dumps(summaries,indent=2))
                print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
