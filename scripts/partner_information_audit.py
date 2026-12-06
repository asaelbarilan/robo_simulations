"""Information counterexample, not an emergence-of-help training experiment."""
import json
from pathlib import Path
import numpy as np
from uavsim.persistent_facility import Config,World,IDLE,SERVICE,CLEAN,WAIT
from uavsim.private_local_history import History

ROOT=Path('examples/partner_information_v1')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    q=np.load('examples/private_local_history_v1/history1_seed1101_step120000.npy')
    records=[]
    for helper in (1,2):
        w=World(Config(agents=6),3300000);mem=History(6,True);rng=np.random.default_rng(3300010);trace=[]
        for t in range(600):
            obs=w.observations(False);s=mem.encode(obs);ready=w.phase==IDLE
            a=np.full(6,WAIT);a[helper]=CLEAN
            a[0]=int(np.argmax(q[0,s[0]]+rng.uniform(0,1e-9,3))) if ready[0] else WAIT
            before=dict(time=t,local_observation=int(obs[0]),history_state=int(s[0]),own_action=int(a[0]),
                        activity_lamp=int(w.observations(True)[0]%2),
                        privileged_service_ids=np.flatnonzero(w.phase==SERVICE).tolist())
            mem.start(ready,obs,a);r=w.step(a)
            trace.append(dict(**before,own_reward=float(r[0]),dirt=float(w.dirt[0])))
        records.append(dict(helper=helper,trace=trace,metrics=w.metrics()))
    keys=['local_observation','history_state','own_action','own_reward','dirt','activity_lamp']
    for a,b in zip(records[0]['trace'],records[1]['trace']):
        assert all(a[k]==b[k] for k in keys)
    differing=sum(a['privileged_service_ids']!=b['privileged_service_ids'] for a,b in zip(records[0]['trace'],records[1]['trace']))
    assert differing>0
    output=dict(seconds=600,identical_focal_streams=True,identity_differing_steps=differing,
                scope='Constructed symmetric helper histories. Scripted helper diagnostic, not training or evidence of emergence.',
                conclusion='At least these helper identities cannot be distinguished from this focal observation/action/reward history, even with the activity lamp.',
                records=records)
    (ROOT/'indistinguishability.json').write_text(json.dumps(output,indent=2))
    print('identical stream600steps; distinct service identity at',differing,'steps')


if __name__=='__main__':main()
