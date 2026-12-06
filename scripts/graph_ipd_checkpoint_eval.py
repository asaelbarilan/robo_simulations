"""Evaluate fixed private-reward policies with original loop; no model updates."""
from pathlib import Path
import argparse,json,hashlib,types,copy
p=argparse.ArgumentParser()
p.add_argument('--checkpoint',required=True);p.add_argument('--donor')
p.add_argument('--mode',choices=['self','mixed','random','shuffled'],default='self')
p.add_argument('--steps',type=int,default=1000);p.add_argument('--seeds',default='10000,10001,10002,10003,10004,10005,10006,10007')
p.add_argument('--out',required=True);p.add_argument('--plumbing-self-donor',action='store_true')
p.add_argument('--intervene-agent',type=int);p.add_argument('--intervene-round',type=int)
p.add_argument('--intervene-action',choices=['sampled','0','1'])
args=p.parse_args()
import graph_ipd_original_loop_smoke as h
import torch,numpy as np
from graph_ipd_information_control import install_shuffled_selector
from graph_ipd_action_intervention import ActionIntervention
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples'/args.out
assert args.out and all(c.isalnum() or c=='_' for c in args.out)
assert not OUT.exists(),'Never overwrite evaluation outputs'
checkpoint=Path(args.checkpoint).resolve();donor=Path(args.donor).resolve() if args.donor else checkpoint
for path in {checkpoint,donor}:
    assert ROOT.resolve() in path.parents,'Only trusted local project checkpoints accepted'
assert args.steps>0
intervene=args.intervene_agent is not None
assert (args.intervene_round is not None)==intervene and (args.intervene_action is not None)==intervene
if intervene:assert 0<=args.intervene_agent<32 and 1<=args.intervene_round<=args.steps and args.mode=='self'
seeds=[int(v) for v in args.seeds.split(',')];assert len(set(seeds))==len(seeds) and all(v>=10000 for v in seeds)
if args.mode=='mixed' and donor==checkpoint:assert args.plumbing_self_donor,'Same checkpoint cannot establish partner transfer'
if args.mode!='mixed':assert not args.donor
weights=torch.load(checkpoint,map_location='cpu');other=torch.load(donor,map_location='cpu')
for policy_path in {checkpoint,donor}:
    training_provenance=json.loads((policy_path.parent/'provenance.json').read_text())
    if training_provenance.get('matching_during_training')=='uniform_random':
        assert args.mode=='random','Random-trained control must not deploy unused learned selector weights'
assert len(weights['actors'])==len(other['actors'])==64
cfg0=OmegaConf.create(json.loads((checkpoint.parent/'effective_config.json').read_text()))
assert cfg0.state.agent_id=='none' and cfg0.population.dqn==32
if args.mode=='mixed':
    donor_cfg=OmegaConf.create(json.loads((donor.parent/'effective_config.json').read_text()))
    assert cfg0.state==donor_cfg.state and cfg0.matgame==donor_cfg.matgame and cfg0.population==donor_cfg.population
    assert weights['round']==other['round'],'Use the same prespecified training milestone'
    if not args.plumbing_self_donor:
        assert weights['repetition']!=other['repetition'],'Partner transfer requires distinct training seeds'
        a=json.loads((checkpoint.parent/'provenance.json').read_text());b=json.loads((donor.parent/'provenance.json').read_text())
        assert (a.get('fix_loss',False),a.get('fix_order',False))==(b.get('fix_loss',False),b.get('fix_order',False))

h.FROZEN=True;h.LONG_RUN=False
runner=h.runner
original_get=h.ray.get;original_factory=runner.get_type_agent;original_population=runner.set_population
h.ray.get=lambda value:value
runner.get_type_agent=lambda name:h.Factory(original_factory(name))
runner.plot_iteration=lambda *a,**kw:None # plotting-only; raw original summaries retained
runner.tqdm=lambda values:values
OUT.mkdir()
protocol=dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),donor=str(donor),donor_sha256=hashlib.sha256(donor.read_bytes()).hexdigest(),mode=args.mode,seeds=seeds,steps=args.steps,learning=False,epsilon='Preserve stored player epsilon; selectors remain stochastic',mixed_rule='Replace players0..15 and their selectors from donor, retain players16..31 from primary',plumbing_only=args.plumbing_self_donor,adaptations=['Original synchronous training loop, updates replaced by buffer reset','Original plots disabled; original per-agent/payoff summaries retained','Fresh initial histories and RNG per evaluation seed; no training history loaded'])
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
if intervene:
    protocol['single_action_intervention']=dict(agent=args.intervene_agent,round=args.intervene_round,action=args.intervene_action,original_sampling_rng_retained=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
if args.mode=='shuffled':
    protocol['information_control']='At every selector decision independently permute current candidate-history rows among candidate identities. Preserve history multiset, candidate set, player observations and policy weights. Separate RNG seeded by evaluation world and selector index. Evaluation intervention only, not local sensing or retraining.'
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
def uniform_sample(self,state,candidates=None):return int(self.rng.choice(candidates))
intervention_tracker=None
def populate(config,idx_rep,rng,game,stm):
    global intervention_tracker
    population,selectors=original_population(config,idx_rep,rng,game,stm)
    for idx,actor in enumerate(h.Actor.all):
        source=other if args.mode=='mixed' and idx//2<16 else weights
        saved=source['actors'][idx];target=actor.obj
        assert saved['name']==target.name
        params=dict(target.named_parameters());assert set(params)==set(saved['parameters'])
        with torch.no_grad():
            for k,v in params.items():
                assert v.shape==saved['parameters'][k].shape
                v.copy_(saved['parameters'][k])
        actor.initial={k:v.detach().clone() for k,v in params.items()}
        if args.mode=='random' and idx%2:target.sample_policy=types.MethodType(uniform_sample,target)
        if args.mode=='shuffled' and idx%2:
            actor.information_audit=install_shuffled_selector(target,config.iteration_modifier*1000+idx)
    if intervene:
        assert config.update_frequency==1 and not config.selected_history
        intervention_tracker=ActionIntervention(h.Actor.all,args.intervene_agent,args.intervene_round,args.intervene_action)
        runner.tqdm=intervention_tracker.loop
    return population,selectors
runner.set_population=populate
records=[]
try:
    for seed in seeds:
        h.Actor.all=[];cfg=copy.deepcopy(cfg0)
        cfg.num_steps=args.steps;cfg.repeat_experiment=1;cfg.num_processes=1;cfg.save_models=False
        cfg.record_step=min(100,args.steps);cfg.agentnet.netsave_step=cfg.record_step
        cfg.iteration_modifier=seed
        out=OUT/f'world{seed}'
        for sub in ['networks/imgs','models/iter0','subfigures/iter0']:(out/sub).mkdir(parents=True,exist_ok=True)
        runner.results_dir=str(out);runner.process_train(cfg,0,str(out))
        if intervene:(out/'action_intervention.json').write_text(json.dumps(intervention_tracker.result(),indent=2))
        actors=[]
        for actor in h.Actor.all:
            assert all(torch.equal(v,actor.initial[k]) for k,v in actor.obj.named_parameters()),'Evaluation changed policy'
            ph=hashlib.sha256()
            for k,v in actor.initial.items():ph.update(k.encode());ph.update(v.numpy().tobytes())
            actors.append(dict(name=actor.obj.name,policy_sha256=ph.hexdigest(),decision_sha256={k:v.hexdigest() for k,v in actor.trace_hashes.items()},first_decisions={k:v[:10] for k,v in actor.trace.items()}))
        assert len(actors)==64
        if args.mode=='shuffled':
            audits=[actor.information_audit for actor in h.Actor.all[1::2]]
            assert all(a['calls']==args.steps and a['candidate_rows']==31*args.steps for a in audits)
            (out/'information_audit.json').write_text(json.dumps(audits,indent=2))
        records.append(dict(seed=seed,actors=actors,policy_unchanged=True))
    (OUT/'result.json').write_text(json.dumps(dict(status='completed frozen-policy evaluation',plumbing_only=args.plumbing_self_donor,worlds=records),indent=2))
    print(f'Completed {args.mode} evaluation: {len(records)} worlds, all policies unchanged',flush=True)
finally:
    h.ray.get=original_get;runner.get_type_agent=original_factory;runner.set_population=original_population
