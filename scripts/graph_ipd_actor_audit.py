"""Observe original Ray actors with original loop ordering; not paper training."""
from pathlib import Path
import os,sys,json,time,subprocess,traceback,copy
DIRECT="--direct" in sys.argv
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/graph_ipd'
OUT=ROOT/('examples/graph_ipd_direct_method_audit_v1' if DIRECT else 'examples/graph_ipd_actor_audit_v1');OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(SOURCE))
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
print('Loading original-version runtime',flush=True)
import numpy as np
import torch
import ray
import psutil,threading
from omegaconf import OmegaConf
from env.matgame import MatrixGameEnv
from env.statemanager import StateManager
from models.ray.dqn import RayDQNAgent
from utils.configs import prepare_config

class DirectMethod:
    def __init__(self, method): self.method=method
    def remote(self,*args,**kwargs):
        value=self.method(*copy.deepcopy(args),**copy.deepcopy(kwargs))
        return value.detach().clone() if isinstance(value,torch.Tensor) else copy.deepcopy(value)

class DirectActor:
    def __init__(self,*args,**kwargs):
        self.instance=RayDQNAgent.__ray_metadata__.modified_class(*args,**kwargs)
    def __getattr__(self,name): return DirectMethod(getattr(self.instance,name))

resolve=(lambda value:value) if DIRECT else ray.get

def main():
    assert not (OUT/'result.json').exists(), 'Do not overwrite completed audit'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
    assert commit=='00ef417f60053569175b2b50d0f0e25ff8eb7007'
    os.chdir(SOURCE)
    cfg=prepare_config('paper/',OmegaConf.load('configs/paper/ps_len5_noid.yaml'))
    assert 'p_favour_cooperation' not in cfg.dqn and 'slack_cfg' not in cfg
    cfg.device='cpu'
    protocol=dict(commit=commit,python=sys.version,torch=torch.__version__,ray=ray.__version__,
        numpy=np.__version__,config=OmegaConf.to_container(cfg,resolve=True),
        execution='direct original class methods; no distributed Ray' if DIRECT else 'distributed Ray actors',
        scope='Three original DQN agents, fixed cyclic diagnostic pairs, twelve rounds. Not a partner-selection learning experiment or paper outcome.',
        adaptations=['Explicit CPU scheduling, two CPU resources, 100MiB object store; no algorithm edits',
                     'Deterministic valid initial action histories for distinguishable observations',
                     'Fixed pairs for transition provenance diagnosis only'])
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Starting direct-method audit' if DIRECT else 'Starting isolated local Ray cluster (CPU only)',flush=True)
    stop_monitor=threading.Event()
    def monitor_parent():
        events=[];last=None
        while not stop_monitor.wait(.5):
            for proc in psutil.process_iter(['pid','ppid','cmdline']):
                try:
                    cmd=' '.join(proc.info['cmdline'] or [])
                    if 'dashboard/agent.py' not in cmd or '/tmp/graph_ipd_actor_audit_v1' not in cmd:continue
                    expected=proc.environ().get('RAY_RAYLET_PID')
                    if expected is None:continue
                    parent=proc.parent()
                    event=dict(pid=proc.pid,ppid=proc.ppid(),parent_pid=None if parent is None else parent.pid,expected=expected)
                    if event!=last:
                        events.append(event);last=event
                        (OUT/'parent_monitor.json').write_text(json.dumps(events,indent=2))
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if not DIRECT: threading.Thread(target=monitor_parent,daemon=True).start()
    if not DIRECT: ray.init(address='local',include_dashboard=False,num_cpus=2,num_gpus=0,
             object_store_memory=100*1024*1024,_temp_dir='/tmp/graph_ipd_actor_audit_v1')
    try:
        game=MatrixGameEnv(cfg.matgame);stm=StateManager(cfg)
        actors=[DirectActor(i,game,copy.deepcopy(cfg),copy.deepcopy(stm),seed_modifier=i) if DIRECT else RayDQNAgent.options(num_gpus=0,num_cpus=.01).remote(i,game,cfg,stm,seed_modifier=i) for i in range(3)]
        for i,actor in enumerate(actors):
            for shift in range(5):
                resolve(actor.store.remote('actions',[(i>>shift)&1,0]))
        pairs=[(0,1),(1,2),(2,0)];records=[];loss_checks=[]
        for round_id in range(12):
            states=np.array(resolve([a.produce_state.remote() for a in actors]))
            if round_id:
                for i,actor in enumerate(actors):
                    buf=resolve(actor.getattr.remote('train_buffer'))
                    ss=np.array(buf['states']);ns=np.array(buf['nstates'][1:]+[states[pairs[i][1]]])
                    actions=torch.tensor(buf['actions'],dtype=torch.int64).reshape(-1,1)
                    rewards=torch.tensor(buf['rewards'],dtype=torch.float32)
                    oldq=resolve(actor.forward.remote(ss)).detach().gather(1,actions)
                    layers=resolve(actor.getattr.remote('layers_target'))
                    with torch.no_grad():
                        x=torch.tensor(ns,dtype=torch.float32)
                        for layer in layers[:-1]:x=torch.relu(layer(x))
                        nextq=layers[-1](x).reshape(len(ns),-1).max(axis=-1).values
                        target=rewards+cfg.dqn.gamma*nextq
                        broadcast=float(((target-oldq)**2).mean())
                        aligned=float(((target[:,None]-oldq)**2).mean())
                    resolve(actor.step_train.remote(states[pairs[i][1]]))
                    actual=float(resolve(actor.getattr.remote('losses'))[-1])
                    assert np.isclose(actual,broadcast,atol=1e-6), (actual,broadcast)
                    loss_checks.append(dict(round=round_id,agent=i,batch=len(ss),actual_loss=actual,
                        broadcast_loss=broadcast,aligned_loss=aligned,
                        target_shape=list(target.shape),prediction_shape=list(oldq.shape)))
            actions=np.zeros((3,2),dtype=np.int32);state_events=[[] for _ in actors]
            for role in range(2):
                refs=[]
                for initiator,pair in enumerate(pairs):
                    agent=pair[role];opponent=pair[1-role]
                    refs.append(actors[agent].act.remote(states[opponent],role==0))
                    state_events[agent].append((initiator,role))
                actions[:,role]=resolve(refs)
            rewards=np.array([game.step(a)[0] for a in actions]);reward_events=[[] for _ in actors]
            for initiator,pair in enumerate(pairs):
                resolve(actors[initiator].store_multiple.remote(dict(actions=actions[initiator],ids_op=pair[1])))
                for role in range(2):
                    agent=pair[role]
                    resolve(actors[agent].store_buffer.remote('rewards',rewards[initiator,role]))
                    reward_events[agent].append((initiator,role))
            for agent,actor in enumerate(actors):
                buf=resolve(actor.getattr.remote('train_buffer'))
                correct=[float(rewards[p,r]) for p,r in state_events[agent]]
                assert np.array_equal(buf['actions'],[actions[p,r] for p,r in state_events[agent]])
                assert np.array_equal(buf['states'],[states[pairs[p][1-r]] for p,r in state_events[agent]])
                assert np.array_equal(buf['rewards'],[rewards[p,r] for p,r in reward_events[agent]])
                records.append(dict(round=round_id,agent=agent,state_events=state_events[agent],
                    reward_events=reward_events[agent],actions=buf['actions'],
                    observed_rewards=list(map(float,buf['rewards'])),aligned_rewards=correct,
                    numeric_mismatch=not np.array_equal(buf['rewards'],correct)))
            print(f'Observed round {round_id+1}/12',flush=True)
        result=dict(protocol='protocol.json',records=records,loss_checks=loss_checks,
            mismatched_numeric_reward_buffers=sum(r['numeric_mismatch'] for r in records),
            losses_differing_from_per_transition=sum(not np.isclose(r['actual_loss'],r['aligned_loss'],atol=1e-6) for r in loss_checks),
            status='Original class methods executed directly' if DIRECT else 'Original distributed actor methods executed' ,
            limitation='Diagnostic matching only; no cooperation or paper replication claim')
        (OUT/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({k:result[k] for k in ['mismatched_numeric_reward_buffers','losses_differing_from_per_transition','status']}),flush=True)
    finally:
        stop_monitor.set()
        ray.shutdown()

if __name__=='__main__':
    try:main()
    except Exception:
        (OUT/'failure.txt').write_text(traceback.format_exc());raise
