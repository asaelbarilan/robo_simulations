"""Execute unmodified author IPPO loop; reduced-budget integration check only.

Not a learned-cooperation result or replication of published training curves.
Uses isolated dependencies and the authors' reproduction release checkout.
"""
from pathlib import Path
import os, sys, json, time, hashlib, importlib, subprocess
GPU_CHECK='--gpu-check' in sys.argv
GPU_TRAIN='--gpu-train' in sys.argv
USE_GPU=GPU_CHECK or GPU_TRAIN
def option(name, default):
    return sys.argv[sys.argv.index(name)+1] if name in sys.argv else default
SEED=int(option('--seed',42))
TRAIN_STEPS=int(option('--steps',800000))
GAMMA_OVERRIDE=float(option('--gamma',.99)) if '--gamma' in sys.argv else None
os.environ['JAX_PLATFORMS']='cuda,cpu' if USE_GPU else 'cpu'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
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
if GPU_CHECK:
    assert INDEPENDENT and not EPISODE_CHECK
    OUT=ROOT/'examples/socialjax_gpu_feasibility_v1'
if GPU_TRAIN:
    assert INDEPENDENT and not EPISODE_CHECK and not GPU_CHECK
    assert TRAIN_STEPS>0 and TRAIN_STEPS%8000==0
    OUT=ROOT/f'examples/socialjax_private_{TRAIN_STEPS}_seed{SEED}_v1'
    if GAMMA_OVERRIDE is not None:
        assert 0<GAMMA_OVERRIDE<1
        OUT=ROOT/f'examples/socialjax_private_{TRAIN_STEPS}_seed{SEED}_gamma{str(GAMMA_OVERRIDE).replace(".","p")}_v1'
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
    # This checkout was created by Windows Git: normalize CRLF consistently
    # when checking it from WSL, without changing source or repository config.
    status=subprocess.check_output(['git','-c','core.autocrlf=true','-c','core.filemode=false',
                                   'status','--porcelain','--untracked-files=no'],cwd=SOURCE,text=True)
    assert not status.strip(),status
    tasks=[option('--task','cleanup')] if '--task' in sys.argv else (['cleanup'] if GPU_CHECK else ['cleanup','harvest_open'])
    assert all(t in ('cleanup','harvest_open') for t in tasks)
    for name in tasks:
        assert not (OUT/f'{name}_result.json').exists(), 'Completed results must not be overwritten'
        with initialize_config_dir(version_base=None,config_dir=str(SOURCE/'algorithms/IPPO/config')):
            cfg=compose(config_name=f'ippo_cnn_{name}',overrides=['reward=individual'])
        config=OmegaConf.to_container(cfg,resolve=True)
        original=json.loads(json.dumps(config))
        config.update(NUM_ENVS=2,NUM_STEPS=32,TOTAL_TIMESTEPS=128,NUM_MINIBATCHES=8,
                      SEED=SEED,WANDB_MODE='disabled')
        if EPISODE_CHECK:
            config.update(NUM_STEPS=250,TOTAL_TIMESTEPS=4000,NUM_MINIBATCHES=10)
        if USE_GPU:
            config.update(NUM_ENVS=8,NUM_STEPS=1000,TOTAL_TIMESTEPS=TRAIN_STEPS if GPU_TRAIN else 16000,NUM_MINIBATCHES=16)
            assert all(d.platform=='gpu' for d in jax.devices())
        assert not config['ENV_KWARGS']['shared_rewards']
        config['PARAMETER_SHARING']=not INDEPENDENT
        if GAMMA_OVERRIDE is not None:config['GAMMA']=GAMMA_OVERRIDE
        effective_reward_flags=require_private_reward(socialjax.make(config['ENV_NAME'],**config['ENV_KWARGS']))
        module=importlib.import_module(f'algorithms.IPPO.ippo_cnn_{name}')
        protocol=dict(source_commit=commit,source_dirty=False,task=name,
            status='Adapted GPU private-reward training; batch and LR horizon differ from paper' if GPU_TRAIN else ('GPU reduced-batch feasibility only; no convergence claim' if GPU_CHECK else 'CPU integration smoke only; no convergence or cooperation claim'),
            original_config=original,executed_config=config,
            effective_reward_flags=effective_reward_flags,
            seed_call=f'jax.random.split(PRNGKey({SEED}),1)[0], matching author runner',
            code_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            jax_version=jax.__version__,devices=[str(x) for x in jax.devices()])
        (OUT/f'{name}_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        wandb.init(project='socialjax-local-reproduction',mode='disabled')
        start=time.monotonic()
        original_log=wandb.log
        if GPU_TRAIN:
            def log_progress(metric):
                original_log(metric)
                update=int(metric['update_step'])
                if update%10==0:
                    progress=dict(task=name,updates=update,env_steps=int(metric['env_step']),
                                  seconds=time.monotonic()-start,status='running; agent-0 metrics only')
                    (OUT/f'{name}_progress.json').write_text(json.dumps(progress,indent=2))
                    print(json.dumps(progress),flush=True)
            wandb.log=log_progress
        print(f'START {name}: 7 agents, private rewards, sharing={not INDEPENDENT}, {config["TOTAL_TIMESTEPS"]} steps',flush=True)
        output=jax.jit(module.make_train(config))(jax.random.split(jax.random.PRNGKey(SEED),1)[0])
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
        env_state=output['runner_state'][1]
        result['final_returned_episode_returns']=np.asarray(env_state.returned_episode_returns).tolist()
        result['final_returned_episode_lengths']=np.asarray(env_state.returned_episode_lengths).tolist()
        (OUT/f'{name}_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        if GPU_TRAIN:
            (OUT/f'{name}_progress.json').write_text(json.dumps(dict(task=name,status='completed',
                env_steps=config['TOTAL_TIMESTEPS'],seconds=result['elapsed_seconds']),indent=2))
        print(json.dumps({k:result[k] for k in ['task','elapsed_seconds','optimizer_steps']}),flush=True)
        wandb.log=original_log
        wandb.finish()

if __name__=='__main__':main()
