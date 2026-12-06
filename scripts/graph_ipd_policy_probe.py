"""Exhaustive policy probe on all32 legal no-ID five-action histories."""
from pathlib import Path
import json,hashlib,sys
import graph_ipd_original_loop_smoke as h
import numpy as np,torch
from omegaconf import OmegaConf
from env.matgame import MatrixGameEnv
from env.statemanager import StateManager
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'examples/graph_ipd_policy_probe5000_v1'
assert not OUT.exists();OUT.mkdir()
checkpoints={'original1000':ROOT/'examples/graph_ipd_long_harness_check_v1/policy_rep0_round1000.pt','original5000':ROOT/'examples/graph_ipd_long_original_v1/policy_rep0_round5000.pt','corrected5000':ROOT/'examples/graph_ipd_long_corrected_v1/policy_rep0_round5000.pt'}
results={}
for name,path in checkpoints.items():
    cfg=OmegaConf.create(json.loads((path.parent/'effective_config.json').read_text()))
    assert cfg.state.len_history==5 and cfg.state.agent_id=='none' and cfg.state.history_type=='single'
    stm=StateManager(cfg);states=stm.get_all_states();labels=stm.get_all_state_ids(states)
    assert states.shape==(32,10) and len(set(labels))==32
    bits=states.reshape(32,5,2).argmax(axis=2)
    assert np.all(states.reshape(32,5,2).sum(axis=2)==1)
    for i in range(32):assert np.array_equal(states[i],stm.encode({'actions':[[int(v),0] for v in bits[i]],'ids_op':[0]*5}))
    d=int(np.flatnonzero(bits.sum(axis=1)==0)[0]);c=int(np.flatnonzero(bits.sum(axis=1)==5)[0])
    weights=torch.load(path,map_location='cpu');game=MatrixGameEnv(cfg.matgame);actors=[]
    for i in range(32):
        pair=[]
        for offset,cls,kind in [(0,h.runner.RayDQNAgent,'dqn'),(1,h.runner.RaySACAgent,'sac_ps')]:
            obj=cls.__ray_metadata__.modified_class(i,game,cfg,stm,name=kind,seed_modifier=i)
            params=dict(obj.named_parameters());saved=weights['actors'][2*i+offset]['parameters'];assert params.keys()==saved.keys()
            with torch.no_grad():
                for k,v in params.items():assert v.shape==saved[k].shape;v.copy_(saved[k])
            pair.append(obj)
        player,selector=pair
        with torch.no_grad():
            q=player(states);greedy=q.argmax(axis=1).numpy();epsilon=float(player.epsilon)
            probabilities=epsilon/2+(1-epsilon)*greedy
            candidates=np.stack([states[d]]*16+[states[c]]*15)
            p=selector(candidates).reshape(-1);assert torch.isclose(p.sum(),torch.tensor(1.))
            chosen_c=float(p[16:].sum())
        category='always_greedy_C' if greedy.sum()==32 else 'always_greedy_D' if greedy.sum()==0 else 'history_conditional'
        actors.append(dict(agent=i,category=category,cooperative_greedy_states=int(greedy.sum()),pC_all_D_history=float(probabilities[d]),pC_all_C_history=float(probabilities[c]),pC_by_history=probabilities.tolist(),selector_mass_on15_C_candidates_vs16_D=chosen_c))
    counts={k:sum(a['category']==k for a in actors) for k in ['always_greedy_C','always_greedy_D','history_conditional']}
    results[name]=dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),history_labels=labels,history_cooperation_counts=bits.sum(axis=1).tolist(),actors=actors,category_counts=counts,selector_uniform_reference=15/31,selector_C_mass_mean=float(np.mean([a['selector_mass_on15_C_candidates_vs16_D'] for a in actors])))
(OUT/'result.json').write_text(json.dumps(dict(status='completed exhaustive legal-input policy probe',scope='One training seed; diagnostic inputs are not measured visitation frequencies; selectors tested on synthetic candidate pool; not a return or reciprocity proof',results=results),indent=2))
print(json.dumps({k:{'counts':v['category_counts'],'selector_C_mass_mean':v['selector_C_mass_mean']} for k,v in results.items()}))
