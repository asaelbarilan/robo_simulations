"""Execute unmodified author IPPO loop; reduced-budget integration check only.

Not a learned-cooperation result or replication of published training curves.
Uses isolated dependencies and the authors' reproduction release checkout.
"""
from pathlib import Path
import os, sys, json, time, hashlib, importlib, subprocess
os.environ['JAX_PLATFORMS']='cpu'
os.environ['WANDB_MODE']='disabled'
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/SocialJax_v1_1_0'
OUT=ROOT/'examples/socialjax_official_smoke_v1'
INDEPENDENT='--independent' in sys.argv
if INDEPENDENT:
    OUT=ROOT/'examples/socialjax_independent_smoke_v1'
EPISODE_CHECK='--episode-check' in sys.argv
if EPISODE_CHECK:
    assert INDEPENDENT, 'Episode check is reserved for independent private-reward learners'
    OUT=ROOT/'examples/socialjax_independent_episode_check_v1'
sys.path.insert(0,str(SOURCE))
import jax
import numpy as np
from hydra import initialize_config_dir, compose
from omegaconf import OmegaConf
from flax import serialization
import wandb
import socialjax
from socialjax_reward_audit import require_private_reward

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
    assert commit=='ac976f2911a2831760b53ac89a5c4229b1c6e12d'
    status=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=SOURCE,text=True)
    assert not status.strip(),status
    for name in ['cleanup','harvest_open']:
        with initialize_config_dir(version_base=None,config_dir=str(SOURCE/'algorithms/IPPO/config')):
            cfg=compose(config_name=f'ippo_cnn_{name}',overrides=['reward=individual'])
        config=OmegaConf.to_container(cfg,resolve=True)
        original=json.loads(json.dumps(config))
        config.update(NUM_ENVS=2,NUM_STEPS=32,TOTAL_TIMESTEPS=128,NUM_MINIBATCHES=8,
                      SEED=42,WANDB_MODE='disabled')
        if EPISODE_CHECK:
            config.update(NUM_STEPS=250,TOTAL_TIMESTEPS=4000,NUM_MINIBATCHES=10)
        assert not config['ENV_KWARGS']['shared_rewards']
        config['PARAMETER_SHARING']=not INDEPENDENT
        effective_reward_flags=require_private_reward(socialjax.make(config['ENV_NAME'],**config['ENV_KWARGS']))
        module=importlib.import_module(f'algorithms.IPPO.ippo_cnn_{name}')
        protocol=dict(source_commit=commit,source_dirty=False,task=name,
            status='CPU integration smoke only; no convergence or cooperation claim',
            original_config=original,executed_config=config,
            effective_reward_flags=effective_reward_flags,
            seed_call='jax.random.split(PRNGKey(42),1)[0], matching author runner',
            code_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            jax_version=jax.__version__,devices=[str(x) for x in jax.devices()])
        (OUT/f'{name}_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        wandb.init(project='socialjax-local-reproduction',mode='disabled')
        start=time.monotonic()
        print(f'START {name}: 7 agents, private rewards, sharing={not INDEPENDENT}, {config["TOTAL_TIMESTEPS"]} steps',flush=True)
        output=jax.jit(module.make_train(config))(jax.random.split(jax.random.PRNGKey(42),1)[0])
        output=jax.block_until_ready(output)
        state=output['runner_state'][0]
        states=state if INDEPENDENT else [state]
        expected_steps=int(config['TOTAL_TIMESTEPS']//config['NUM_ENVS']//config['NUM_STEPS'])*config['UPDATE_EPOCHS']*config['NUM_MINIBATCHES']
        assert all(int(s.step)==expected_steps for s in states)
        params=[s.params for s in states] if INDEPENDENT else state.params
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params))
        (OUT/f'{name}_params.msgpack').write_bytes(serialization.to_bytes(params))
        metrics={k:np.asarray(v).tolist() for k,v in output['metrics'].items()}
        result=dict(task=name,elapsed_seconds=time.monotonic()-start,
            optimizer_steps=[int(s.step) for s in states],parameters_finite=True,metrics=metrics,
            caution='Reduced budget; episodes remain 1000 steps. Not training-curve reproduction.')
        (OUT/f'{name}_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({k:result[k] for k in ['task','elapsed_seconds','optimizer_steps']}),flush=True)
        wandb.finish()

if __name__=='__main__':main()
