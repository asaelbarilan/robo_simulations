"""Execute original train_ray.process_train synchronously; explicit runtime adaptation.
No learning equations, reward definitions or ordering are patched.
"""
from pathlib import Path
import copy,importlib.util,json,os,random,sys,time,traceback,subprocess,hashlib
PAPER_PILOT="--paper-pilot" in sys.argv
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/graph_ipd'
OUT=ROOT/('examples/graph_ipd_original_loop_paper_pilot_v1' if PAPER_PILOT else 'examples/graph_ipd_original_loop_smoke_v1')
sys.path.insert(0,str(SOURCE));os.chdir(SOURCE)
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
print('Loading original training loop',flush=True)
import numpy as np
import torch,ray
from omegaconf import OmegaConf
from utils.configs import prepare_config
spec=importlib.util.spec_from_file_location('original_train_ray',SOURCE/'bin/train_ray.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

def snapshot(value):
    if isinstance(value,torch.Tensor):return value.detach().clone()
    if isinstance(value,dict):return {k:snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(snapshot(v) for v in value)
    return copy.deepcopy(value)

class Method:
    def __init__(self,actor,name):self.actor,self.name=actor,name
    def remote(self,*args,**kwargs):
        old=torch.get_rng_state(),np.random.get_state(),random.getstate()
        torch.set_rng_state(self.actor.rng[0]);np.random.set_state(self.actor.rng[1]);random.setstate(self.actor.rng[2])
        try:
            result=getattr(self.actor.obj,self.name)(*snapshot(args),**snapshot(kwargs))
            self.actor.calls[self.name]=self.actor.calls.get(self.name,0)+1
            return snapshot(result)
        finally:
            self.actor.rng=torch.get_rng_state(),np.random.get_state(),random.getstate()
            torch.set_rng_state(old[0]);np.random.set_state(old[1]);random.setstate(old[2])

class Actor:
    all=[]
    def __init__(self,cls,*args,**kwargs):
        old=torch.get_rng_state(),np.random.get_state(),random.getstate()
        self.obj=cls(*snapshot(args),**snapshot(kwargs));self.calls={}
        self.rng=torch.get_rng_state(),np.random.get_state(),random.getstate()
        torch.set_rng_state(old[0]);np.random.set_state(old[1]);random.setstate(old[2])
        self.initial={k:v.detach().clone() for k,v in self.obj.named_parameters()}
        self.all.append(self)
    def __getattr__(self,name):return Method(self,name)

class Factory:
    def __init__(self,cls):self.cls=cls.__ray_metadata__.modified_class
    def options(self,**kwargs):return self
    def remote(self,*args,**kwargs):return Actor(self.cls,*args,**kwargs)

def main():
    assert not OUT.exists(),'Fresh output required'
    OUT.mkdir()
    config_path='configs/paper/ps_len5_noid.yaml' if PAPER_PILOT else 'configs/smoke/smoke_ps.yaml'
    cfg=prepare_config('paper/' if PAPER_PILOT else 'smoke/',OmegaConf.load(config_path))
    if PAPER_PILOT:
        cfg.num_steps=1000;cfg.repeat_experiment=1;cfg.num_processes=1;cfg.save_models=False
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
    assert commit=='00ef417f60053569175b2b50d0f0e25ff8eb7007'
    (OUT/'provenance.json').write_text(json.dumps(dict(commit=commit,source_config=config_path,runner_sha256=hashlib.sha256((SOURCE/'bin/train_ray.py').read_bytes()).hexdigest(),python=sys.version,torch=torch.__version__,ray=ray.__version__,numpy=np.__version__,paper_pilot=PAPER_PILOT,overrides=['1000 rounds instead of 200000; one repetition instead of twenty; sequential execution; model export disabled'] if PAPER_PILOT else []),indent=2))
    assert set(cfg.population)=={'dqn'} and 'p_favour_cooperation' not in cfg.dqn
    assert 'slack_cfg' not in cfg and cfg.select_partner
    (OUT/'effective_config.json').write_text(json.dumps(OmegaConf.to_container(cfg,resolve=True),indent=2))
    original_get=ray.get;original_factory=runner.get_type_agent
    ray.get=lambda value:value
    runner.get_type_agent=lambda name:Factory(original_factory(name))
    runner.results_dir=str(OUT)
    for path in ['networks/imgs','models','subfigures']:(OUT/path).mkdir(parents=True,exist_ok=True)
    start=time.time()
    try:
        for rep in range(cfg.repeat_experiment):
            (OUT/f'models/iter{rep}').mkdir();(OUT/f'subfigures/iter{rep}').mkdir()
            runner.process_train(cfg,rep,str(OUT))
        records=[]
        for actor in Actor.all:
            current=dict(actor.obj.named_parameters())
            records.append(dict(name=actor.obj.name,calls=actor.calls,
                changed_parameters=[k for k,v in current.items() if not torch.equal(v,actor.initial[k])]))
        assert len(records)==cfg.repeat_experiment*sum(cfg.population.values())*2
        assert all(x['changed_parameters'] for x in records)
        (OUT/'result.json').write_text(json.dumps(dict(status='completed synchronous original-loop smoke; not paper-scale replication',seconds=time.time()-start,actors=records,adaptations=['Synchronous method calls replace Ray RPC; independent Torch/NumPy/Python RNG state per actor','Inputs and outputs copied; original learning equations, loop ordering and rewards unchanged','Configuration and run overrides recorded in effective_config.json and provenance.json'],remaining='Distributed equivalence and paper-scale outcomes unverified'),indent=2))
        print(f'Completed original loop: {cfg.repeat_experiment} repetitions, all {len(records)} agent/selector instances changed parameters',flush=True)
    finally:ray.get=original_get;runner.get_type_agent=original_factory

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():(OUT/'failure.txt').write_text(traceback.format_exc())
        raise
