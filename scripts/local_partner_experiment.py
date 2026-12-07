"""Fixed-seed native3D pilot. No social reward, global policy input or selection.

Run from repository: python scripts/local_partner_experiment.py --steps 20000
"""
import argparse
import json
from pathlib import Path
import numpy as np
from uavsim.local_partner import PartnerLearner
from uavsim.local_facility import LocalLearner
from uavsim.directed_facility import DirectedWorld
from uavsim.facility_observation import observe

ROOT = Path(__file__).resolve().parents[1]


def population(cls, n, seed, source=None):
    agents = [cls(i, n, seed+800000+i, max_age=120) for i in range(n)]
    if source is not None:
        for a, s in zip(agents, source):
            a.q = s.q.copy()
    return agents


def evaluate(source, seed, steps, record=False, disable_service=False):
    agents = population(type(source[0]), len(source), seed, source)
    world = DirectedWorld(len(agents), seed, False, record)
    original = [a.q.copy() for a in agents]
    for t in range(steps):
        actions = [a.decision(observe(world, i, 5.), learning=False) for i,a in enumerate(agents)]
        if disable_service:
            actions = [0 if action >= 2 else action for action in actions]
        reward = world.step(actions)
        for i,a in enumerate(agents):
            a.reward(float(reward[i]))
    assert all(a.q == q and a.updates == 0 for a,q in zip(agents, original))
    return world


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--agents', type=int, default=3)
    parser.add_argument('--out', default='examples/local_partner_v1')
    args=parser.parse_args();out=ROOT/args.out;out.mkdir(parents=True, exist_ok=True)
    protocol=dict(training_seeds=[2101,2102,2103],evaluation_seeds=[4101,4102,4103],
                  steps=args.steps,agents=args.agents,radius=5,memory_seconds=120,
                  reward='own delivery +4; own service start -0.4; no other terms',
                  video='first training seed, first evaluation seed, final checkpoint',
                  caveat='ground robots; abstract service, no contacts, aerial dynamics or threats')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    results=[]
    for label,cls in [('local_history',PartnerLearner),('no_partner_history',LocalLearner)]:
        for seed in protocol['training_seeds']:
            agents=population(cls,args.agents,seed)
            initial=evaluate(agents,4101,960,record=seed==2101 and label=='local_history')
            if initial.record:
                (out/'initial_trace.json').write_text(json.dumps(dict(frames=initial.trace,events=initial.events,metrics=initial.metrics(),home=initial.home.tolist(),job=initial.job.tolist(),stations=initial.stations.tolist())))
            world=DirectedWorld(args.agents,seed,False);curve=[]
            for t in range(args.steps):
                epsilon=max(.05,.6-.55*t/(.8*args.steps))
                actions=[a.decision(observe(world,i,5.),epsilon) for i,a in enumerate(agents)]
                reward=world.step(actions)
                for i,a in enumerate(agents):a.reward(float(reward[i]))
                if (t+1)%5000==0:
                    curve.append(world.metrics());print(label,seed,t+1,'jobs',sum(world.jobs),flush=True)
            (out/f'{label}_{seed}_policy.json').write_text(json.dumps([[[list(k),v] for k,v in a.q.items()] for a in agents]))
            rows=[]
            for es in protocol['evaluation_seeds']:
                record=label=='local_history' and seed==2101 and es==4101
                w=evaluate(agents,es,960,record)
                blocked=evaluate(agents,es,960,disable_service=True)
                rows.append(dict(seed=es,normal=w.metrics(),service_disabled=blocked.metrics()))
                if record:
                    (out/'trained_trace.json').write_text(json.dumps(dict(frames=w.trace,events=w.events,metrics=w.metrics(),home=w.home.tolist(),job=w.job.tolist(),stations=w.stations.tolist())))
            results.append(dict(method=label,seed=seed,initial=initial.metrics(),evaluation=rows,training_curve=curve))
            (out/'results.json').write_text(json.dumps(results,indent=2))
            print('DONE',label,seed,[sum(r['normal']['jobs']) for r in rows],flush=True)


if __name__=='__main__':main()
