"""Exploratory follow-up: distinguish group size from facility capacity.

Declared after primary3-agent success/6-agent failure; fresh train/test seeds.
Full2x3 grid retained; no selection of best coefficient on evaluation results.
"""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,time
import numpy as np
from uavsim import persistent_facility
from uavsim.persistent_facility import Config,train,rollout,scripted

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    spec=dict(agents=6,clean_rates=[.75,1.5],alphas=[0,.5,1],training_seeds=[901,902,903],steps=30000,
        evaluation_seeds=list(range(1900000,1900020)),seconds=480,
        source_hash=hashlib.sha256(Path(persistent_facility.__file__).read_bytes()).hexdigest(),
        motivation='Exploratory follow-up to3-agent success/6-agent failure: physicalcapacity stayedfixed while demand doubled. Does increasing service rate change the conclusion?',
        interpretation='Fixed alpha values, not learned social preferences. Doubling cleaning rate changes repair productivity, not every dimension of capacity.')
    protocol=a.out/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==spec
    else:protocol.write_text(json.dumps(spec,indent=2),encoding='utf8')
    for rate in spec['clean_rates']:
        cfg=Config(agents=6,clean_rate=rate)
        for alpha in spec['alphas']:
            for seed in spec['training_seeds']:
                key=f'rate{rate}_alpha{alpha}_seed{seed}';path=a.out/(key+'.json')
                if path.exists():assert json.loads(path.read_text())['protocol']==spec;continue
                t=time.time();q,curve=train(cfg,alpha,.99,seed,spec['steps'])
                rows=[rollout(cfg,q,s,480).metrics() for s in spec['evaluation_seeds']]
                result=dict(protocol=spec,config=asdict(cfg),alpha=alpha,seed=seed,curve=curve,evaluation=rows,seconds=time.time()-t)
                np.save(a.out/(key+'.npy'),q);path.write_text(json.dumps(result,indent=2),encoding='utf8')
                print(key,round(np.mean([r['team_return'] for r in rows]),1),flush=True)
        refs={policy:[scripted(cfg,s,480,policy).metrics() for s in spec['evaluation_seeds']] for policy in ('never_clean','threshold')}
        (a.out/f'references_rate{rate}.json').write_text(json.dumps(refs,indent=2),encoding='utf8')
    (a.out/'complete.json').write_text(json.dumps(dict(models=18,protocol=spec),indent=2),encoding='utf8')

if __name__=='__main__':main()
