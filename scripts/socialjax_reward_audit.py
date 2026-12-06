"""Audit effective reward mechanisms, not the authors' filename/REWARD label."""
from pathlib import Path
import os,sys,json,hashlib
os.environ.setdefault('JAX_PLATFORMS','cpu')
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/SocialJax_v1_1_0'
sys.path.insert(0,str(SOURCE))
FLAGS=('shared_rewards','svo','interest','inequity_aversion')

def inspect_reward(env):
    # Only these pinned implementations have been audited. Harvest has no cf
    # constructor/branch, while Clean_up does. Unknown types must be reviewed.
    name=type(env).__name__
    if name not in ('Clean_up','Harvest_open'):
        raise ValueError('Unaudited environment type: '+name)
    fields=FLAGS+('cf',) if name=='Clean_up' else FLAGS
    return {field:bool(getattr(env,field)) for field in fields}

def require_private_reward(env):
    flags=inspect_reward(env)
    active=[k for k,v in flags.items() if v]
    if active:raise ValueError('Not a strict individual reward environment: '+', '.join(active))
    return flags

def main():
    import socialjax
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    rows=[]
    for algorithm in ['IPPO','TRANSFER']:
        for task in ['cleanup','harvest_open']:
            with initialize_config_dir(version_base=None,config_dir=str(SOURCE/f'algorithms/{algorithm}/config')):
                config=OmegaConf.to_container(compose(config_name=f'{algorithm.lower()}_cnn_{task}',
                    overrides=['reward=individual'] if algorithm=='IPPO' else []),resolve=True)
            env=socialjax.make(config['ENV_NAME'],**config['ENV_KWARGS'])
            rejected=False
            try:require_private_reward(env)
            except ValueError:rejected=True
            assert rejected==(algorithm=='TRANSFER')
            rows.append(dict(algorithm=algorithm,task=task,label=config.get('REWARD'),
                flags=inspect_reward(env),strict_private_gate='rejected' if rejected else 'passed',
                s_interest=getattr(env,'s_interest',None),config=config))
    # Check the executed configs of OUR saved training runs, independently of labels.
    own=[]
    for family in ['socialjax_official_smoke_v1','socialjax_independent_smoke_v1','socialjax_independent_episode_check_v1']:
        for task in ['cleanup','harvest_open']:
            p=ROOT/f'examples/{family}/{task}_protocol.json'
            cfg=json.loads(p.read_text())['executed_config']
            env=socialjax.make(cfg['ENV_NAME'],**cfg['ENV_KWARGS'])
            own.append(dict(family=family,task=task,flags=require_private_reward(env),
                protocol_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    result=dict(status='Effective environment flags checked against pinned runtime; historical author checkpoint training remains unverified',
        mechanism='TRANSFER config uses s=0.25: utility = 0.25*r_i + 0.125*sum(other rewards) for seven agents',
        config_checks=rows,own_run_checks=own,
        limitation='Does not infer historical checkpoint training from current configuration or behavior.')
    out=ROOT/'examples/socialjax_author_checkpoints_v1/reward_gate_audit.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'config_checks':[{k:r[k] for k in ['algorithm','task','label','flags','strict_private_gate']} for r in rows],
        'own_executed_configs_passed':len(own)}))

if __name__=='__main__':main()
