"""Diagnostic exhaustive player responses; no unused random-training selectors."""
from pathlib import Path
import json
import hashlib
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--round', type=int, choices=[20000, 50000, 100000, 200000], default=100000)
ROUND = parser.parse_args().round
import graph_ipd_original_loop_smoke as h
import numpy as np
import torch
from omegaconf import OmegaConf
from env.matgame import MatrixGameEnv
from env.statemanager import StateManager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / f'examples/graph_ipd_player_probe{ROUND}_v1'
assert not OUT.exists(), 'Do not overwrite a probe'
results = {}
for regime in ['learned', 'random']:
    for condition in ['original', 'corrected']:
        directory = ROOT / f'examples/graph_ipd_{"random_" if regime=="random" else ""}long_{condition}_v1'
        path = directory / f'policy_rep0_round{ROUND}.pt'
        cfg = OmegaConf.create(json.loads((directory / 'effective_config.json').read_text()))
        assert cfg.state.len_history == 5 and cfg.state.agent_id == 'none' and cfg.state.history_type == 'single'
        stm = StateManager(cfg); states = stm.get_all_states()
        bits = states.reshape(32, 5, 2).argmax(axis=2)
        assert states.shape == (32, 10) and len({tuple(b) for b in bits}) == 32
        for i in range(32):
            assert np.array_equal(states[i], stm.encode({'actions': [[int(v), 0] for v in bits[i]], 'ids_op': [0]*5}))
        weights = torch.load(path, map_location='cpu')
        assert weights['round'] == ROUND and weights['repetition'] == 0
        actors = []
        for agent in range(32):
            player = h.runner.RayDQNAgent.__ray_metadata__.modified_class(agent, MatrixGameEnv(cfg.matgame), cfg, stm, name='dqn', seed_modifier=agent)
            params = dict(player.named_parameters()); saved = weights['actors'][2*agent]['parameters']
            assert params.keys() == saved.keys() and 'epsilon' in params
            with torch.no_grad():
                for k, value in params.items():
                    assert value.shape == saved[k].shape
                    value.copy_(saved[k])
                q = player(states).numpy()
            assert np.isfinite(q).all() and q.shape == (32, 2)
            assert all(torch.equal(v, saved[k]) for k, v in player.named_parameters())
            greedy = q.argmax(axis=1)
            epsilon = float(player.epsilon)
            assert 0 <= epsilon <= 1
            category = 'always_greedy_C' if greedy.sum() == 32 else 'always_greedy_D' if greedy.sum() == 0 else 'history_conditional'
            actors.append(dict(agent=agent, category=category, greedy_actions=greedy.tolist(),
                q_C_minus_D=(q[:, 1]-q[:, 0]).tolist(), epsilon=epsilon,
                pC_by_history=(epsilon/2+(1-epsilon)*greedy).tolist()))
        counts = {c: sum(a['category'] == c for a in actors) for c in ['always_greedy_C', 'always_greedy_D', 'history_conditional']}
        results[f'{regime}_{condition}'] = dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            history_bits=bits.tolist(), category_counts=counts, actors=actors)
OUT.mkdir()
(OUT / 'result.json').write_text(json.dumps(dict(status='Complete exhaustive player diagnostic', training_round=ROUND, results=results,
    limits=['All32 legal histories, not their visitation distribution', 'Greedy category describes action rule, not motive or causal reciprocity',
            'One training population per regime/condition', 'Random-training selector networks not inspected or deployed',
            'Retained epsilon is a saved non-trainable parameter; probabilities include random exploration']), indent=2))
print(json.dumps({k: v['category_counts'] for k, v in results.items()}))
