"""Compatibility entry point for the extracted single-UAV scene catalogue."""
from pathlib import Path
import yaml
from .adapters.gym.capability_env import CapabilityEnv,SCENARIOS,OBSTACLE_SCENARIOS
from .adapters.gym.capability_plans import PLAN_SCENARIOS
from .contracts import MissionSpec
from .contracts.mission import SuccessCriteria,MissionConstraints

def catalogue():return list(SCENARIOS+OBSTACLE_SCENARIOS+PLAN_SCENARIOS)
def merge(a,b):
    out=dict(a)
    for k,v in b.items():out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else v
    return out
def load(path):
    data=yaml.safe_load(path.read_text(encoding='utf8'));base=data.pop('_base_',[])
    if isinstance(base,str):base=[base]
    out={}
    for name in base:out=merge(out,load(path.parent/name))
    return merge(out,data)
def make(name):
    cfg=load(Path(__file__).parent/'configs'/f'capability_{name}.yaml')
    mission=MissionSpec(mission_id='native-scene',instruction=cfg['instruction'],task_family=cfg['task_family'],success=SuccessCriteria.model_validate(cfg['params']['success']),constraints=MissionConstraints.model_validate(cfg['params']['constraints']))
    return CapabilityEnv(**cfg['params']),mission
