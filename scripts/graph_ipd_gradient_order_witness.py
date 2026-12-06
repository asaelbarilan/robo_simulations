"""Algebraic diagnostic: reward permutation is hidden by broadcast TD loss."""
from pathlib import Path
import torch,json
q0=torch.tensor([[.1],[.4],[-.2]],dtype=torch.float64)
r=torch.tensor([-.3,.2,.3],dtype=torch.float64);v=torch.tensor([.2,.7,-.4],dtype=torch.float64)
def calc(rewards,aligned):
    q=q0.clone().requires_grad_();y=rewards+.99*v
    loss=((q[:,0]-y)**2).mean() if aligned else ((q-y)**2).mean();loss.backward()
    return {'loss':loss.item(),'gradient':q.grad[:,0].tolist()}
a=calc(r,False);b=calc(r[[2,0,1]],False);c=calc(r,True);d=calc(r[[2,0,1]],True)
assert torch.allclose(torch.tensor(a['gradient'],dtype=torch.float64),torch.tensor(b['gradient'],dtype=torch.float64),rtol=0,atol=1e-12)
assert not torch.allclose(torch.tensor(c['gradient']),torch.tensor(d['gradient']))
out=Path(__file__).resolve().parents[1]/'examples/graph_ipd_corrections_comparison_v1';out.mkdir(exist_ok=True)
(out/'gradient_order_witness.json').write_text(json.dumps({'prediction':'With broadcast loss and detached targets, permuting rewards preserves mean target, hence each prediction gradient. This does not hold for aligned per-transition loss. Floating point arithmetic may break exact trajectory identity.','derivative':'dL/dq_j = (2/B)*(q_j - mean_i(r_i + gamma*v_i))','broadcast_original':a,'broadcast_permuted':b,'aligned_original':c,'aligned_permuted':d},indent=2))
print('Gradient permutation witness passed')
