"""Minimal source/operator witnesses, NOT a run of the paper's Ray agents."""
from pathlib import Path
import json,hashlib,subprocess
import torch

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/graph_ipd'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
assert commit=='00ef417f60053569175b2b50d0f0e25ff8eb7007'
source=(SOURCE/'models/ray/dqn.py').read_text(encoding='utf-8')
assert 'oldq = self(states).gather(1, actions)' in source
assert 'newq = rewards + self.gamma * nextq' in source
assert 'loss = torch.mean((newq - oldq) ** 2)' in source
q=torch.tensor([[1.],[2.],[3.]],requires_grad=True)
target=torch.tensor([4.,5.,6.])
broadcast=(target-q)**2;aligned=(target[:,None]-q)**2
assert broadcast.shape==(3,3) and aligned.shape==(3,1)
g_broadcast=torch.autograd.grad(broadcast.mean(),q,retain_graph=True)[0]
g_aligned=torch.autograd.grad(aligned.mean(),q)[0]
assert not torch.allclose(g_broadcast,g_aligned)
pairs=[(0,1),(1,2),(2,0)];state_events=[[] for _ in pairs];reward_events=[[] for _ in pairs]
# The two loop nestings below mirror train_ray.py, not a simulated Ray runtime.
for role in range(2):
    for initiator in range(3):
        state_events[pairs[initiator][role]].append((initiator,role))
for initiator in range(3):
    for role in range(2):
        reward_events[pairs[initiator][role]].append((initiator,role))
result=dict(source_commit=commit,torch_version=torch.__version__,
    dqn_sha256=hashlib.sha256((SOURCE/'models/ray/dqn.py').read_bytes()).hexdigest(),
    status='Source expressions and tensor/loop witnesses only; full Ray actor execution still required',
    broadcast_shape=list(broadcast.shape),aligned_shape=list(aligned.shape),
    broadcast_loss=float(broadcast.mean().detach()),aligned_loss=float(aligned.mean().detach()),
    broadcast_gradient=g_broadcast.tolist(),aligned_gradient=g_aligned.tolist(),
    pairing_example=pairs,state_action_event_order=state_events,reward_event_order=reward_events,
    mismatched_agents=[i for i in range(3) if state_events[i]!=reward_events[i]],
    limitation='Does not measure impact on the published cooperation results. Preserve original reproduction and corrected variant separately.')
(ROOT/'docs/graph_ipd_operator_witness.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
