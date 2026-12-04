"""Post-pilot diagnostic: stochastic policies, confidence and material donor costs."""
from pathlib import Path
import argparse,json
import numpy as np
from uavsim.ball_relay import BallConfig,BallWorld
from uavsim.ball_learning import rollout,encode,local_mask,distribution


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();rows=[]
    for file in sorted(a.directory.glob('ball_budget*_seed*.json')):
        data=json.loads(file.read_text());cfg=BallConfig(**data['config'])
        logits=np.load(file.with_suffix('.npz'))['logits'];stochastic=[];confidence=[];donors=[]
        for es in range(980000,980100):
            w,_=rollout(cfg,logits,es,greedy=False);stochastic.append(w.metrics())
            start=BallWorld(cfg,es);i=start.owner;obs=start.observations()[i]
            prob,_=distribution(logits[i,encode(obs)],local_mask(obs),0)
            confidence.append(dict(seed=es,initial_owner=i,probabilities=prob.tolist(),
                max_probability=float(prob.max()),entropy=float(-np.sum(prob[prob>0]*np.log(prob[prob>0])))))
        for r in data['evaluation']:
            donor=r['initial_owner'];own=r['material'][donor];others=sum(r['material'])-own
            donors.append(dict(seed=r['seed'],initial_owner=donor,material=own,others=others,
                costly_help_vs_initial_owner_always_holds=bool(own<0 and others>0),
                own_gain_if_always_holds=-own,team_change_if_always_holds=-r['team_return'],
                participants=sum(d>1e-6 or l>0 for d,l in zip(r['distance'],r['launches']))))
        rows.append(dict(model=data['key'],budget=cfg.movement_budget,alpha=data['alpha'],
            training_seed=data['training_seed'],stochastic_goal_rate=float(np.mean([r['goal'] for r in stochastic])),
            mean_initial_max_probability=float(np.mean([r['max_probability'] for r in confidence])),
            stochastic_runs=stochastic,initial_confidence=confidence,donor_counterfactual=donors))
    (a.directory/'policy_audit.json').write_text(json.dumps(dict(
        status='exploratory post-pilot diagnostic',stochastic_evaluation_seeds=list(range(980000,980100)),
        notes=['No change to training or primary evaluation.','Always-hold initial owner keeps every drone stationary and returns zero under these primitives.',
               'Cost is relative to this explicit alternative, not proof of motive.','Greedy success does not establish a confident stochastic policy.'],rows=rows),indent=2),encoding='utf8')
    print(json.dumps([dict(model=r['model'],stochastic_goals=round(r['stochastic_goal_rate'],2),
                          initial_max_probability=round(r['mean_initial_max_probability'],3)) for r in rows]))

if __name__=='__main__':main()
