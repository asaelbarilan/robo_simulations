"""All-agent evaluation of official private IPPO checkpoints against initialization.

No updates, no model selection, two predeclared fresh seeds. Not paper curves.
Action RNG splitting follows the authors' evaluation helper (per-agent keys).
"""
from pathlib import Path
import os,sys,json,time,hashlib
os.environ['JAX_PLATFORMS']='cuda,cpu' if '--gpu' in sys.argv else 'cpu'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/SocialJax_v1_1_0'
sys.path.insert(0,str(SOURCE))
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
import socialjax
from algorithms.utils.networks import ActorCritic
from socialjax_checkpoint_inventory import load_arrays
from socialjax_reward_audit import require_private_reward

def main():
    task=sys.argv[1] if len(sys.argv)>1 else 'cleanup'
    if task=='all':
        assert '--run' in sys.argv and '--disable-clean' not in sys.argv
        for task_name in ['cleanup','harvest_open']:
            sys.argv[1]=task_name
            main()
        return
    official='--official' in sys.argv
    no_clean='--disable-clean' in sys.argv
    custom=sys.argv[sys.argv.index('--run')+1] if '--run' in sys.argv else None
    ecology='--ecology' in sys.argv
    observe_stock=task=='harvest_open'
    if ecology:assert custom and task=='harvest_open' and not no_clean
    assert not (custom and official)
    if no_clean:assert (official or custom) and task=='cleanup'
    base=ROOT/'examples/socialjax_independent_episode_check_v1'
    if custom:
        assert Path(custom).name==custom and custom.startswith('socialjax_private_')
        base=ROOT/'examples'/custom
    seeds=list(range(27001,27009)) if custom else [17001,17002]
    protocol=json.loads((base/f'{task}_protocol.json').read_text())
    assert (base/f'{task}_result.json').exists()
    cfg=protocol['executed_config']
    if official:
        cfg=json.loads(json.dumps(protocol['original_config']))
        cfg['SEED']=30
    assert not cfg['ENV_KWARGS']['shared_rewards']
    assert cfg['PARAMETER_SHARING']==official
    env=socialjax.make(cfg['ENV_NAME'],**cfg['ENV_KWARGS'])
    effective_flags=require_private_reward(env)
    net=ActorCritic(env.action_space().n,activation=cfg['ACTIVATION'])
    dummy=jnp.zeros((1,*env.observation_space()[0].shape))
    train_rng=jax.random.split(jax.random.PRNGKey(cfg['SEED']),1)[0]
    _,init_rng=jax.random.split(train_rng)
    template=net.init(init_rng,dummy)
    initial=template if official else [template for _ in range(7)]
    checkpoint=(SOURCE/'checkpoints'/f'{cfg["ENV_NAME"]}_seed30_reward_individual.pkl') if official else (base/f'{task}_params.msgpack')
    trained=load_arrays(checkpoint) if official else serialization.from_bytes(initial,checkpoint.read_bytes())
    assert jax.tree.structure(initial)==jax.tree.structure(trained)
    assert all(a.shape==b.shape for a,b in zip(jax.tree.leaves(initial),jax.tree.leaves(trained)))
    outdir=ROOT/('examples/socialjax_author_checkpoints_v1' if official else 'examples/socialjax_frozen_eval_v1');outdir.mkdir(exist_ok=True)
    if no_clean:
        outdir=ROOT/'examples/socialjax_author_no_clean_v1';outdir.mkdir(exist_ok=True)
    if custom:
        outdir=base/('eval_ecology' if ecology else ('eval_no_clean' if no_clean else 'eval'));outdir.mkdir(exist_ok=True)
    assert not (outdir/f'{task}.json').exists(), 'Do not overwrite completed evaluations'
    (outdir/f'{task}_eval_protocol.json').write_text(json.dumps(dict(
        seeds=seeds,steps=1000,checkpoint=str(checkpoint),effective_reward_flags=effective_flags,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        intervention='Replace every requested cleaning action 8 with stay 6; frozen policies' if no_clean else 'none',
        selection='Fixed final checkpoint at declared training budget; no return-based policy selection',
        training_provenance='Author checkpoint excluded from strict private-training evidence: output filename collides with TRANSFER/SVO and latest checkpoint commit fixes transfer. See provenance_audit.json.' if official else 'Our saved independent private-reward training run'),indent=2),encoding='utf-8')
    def evaluate(params,key):
        key,reset_key=jax.random.split(key)
        obs,state=env.reset(reset_key)
        def step(carry,_):
            key,obs,state=carry
            actions=[]
            if official:
                pi,_=net.apply(params,obs)
                key,action_key=jax.random.split(key)
                actions=pi.sample(seed=action_key)
            else:
                for i in range(7):
                    pi,_=net.apply(params[i],obs[i][None,...])
                    key,action_key=jax.random.split(key)
                    actions.append(pi.sample(seed=action_key).squeeze())
            key,step_key=jax.random.split(key)
            intended=jnp.stack(actions)
            if no_clean:actions=jnp.where(intended==8,6,intended)
            apples=jnp.sum(state.grid==3) if observe_stock else jnp.asarray(-1)
            obs,state,reward,done,info=env.step(step_key,state,actions)
            return (key,obs,state),(jnp.asarray(reward),jnp.stack(actions),done['__all__'],intended,apples)
        _,trace=jax.lax.scan(step,(key,obs,state),None,length=1000)
        return trace
    evaluate=jax.jit(evaluate)
    rows=[]
    for seed in seeds:
        for label,params in [('reference_initial' if official else 'initial',initial),('author_checkpoint' if official else f'trained_{cfg["TOTAL_TIMESTEPS"]}',trained)]:
            start=time.monotonic()
            rewards,actions,dones,intended,apples=map(np.asarray,jax.block_until_ready(evaluate(params,jax.random.PRNGKey(seed))))
            assert rewards.shape==(1000,7) and actions.shape==(1000,7)
            assert np.isfinite(rewards).all() and int(dones.sum())==1
            row=dict(task=task,seed=seed,policy=label,returns_by_agent=rewards.sum(axis=0).tolist(),
                     completed_episodes=int(dones.sum()),seconds=time.monotonic()-start)
            if task=='cleanup':
                row['clean_actions_by_agent']=(actions==8).sum(axis=0).tolist()
                row['requested_clean_actions_by_agent']=(intended==8).sum(axis=0).tolist()
            if ecology:
                with np.load(base/'eval'/f'{task}_{seed}_{label}.npz') as reference:
                    assert np.array_equal(rewards,reference['rewards']) and np.array_equal(actions,reference['actions'])
                row['instrumentation_preserves_actions_and_rewards']=True
            if observe_stock:
                zero=np.flatnonzero(apples==0)
                row['first_zero_stock_step']=int(zero[0]) if len(zero) else None
                row['final_preterminal_stock']=int(apples[-1])
            rows.append(row)
            extra={'apples_before_step':apples} if observe_stock else {}
            np.savez_compressed(outdir/f'{task}_{seed}_{label}.npz',rewards=rewards,actions=actions,dones=dones,intended=intended,**extra)
            print(json.dumps(row),flush=True)
    result=dict(status='Author checkpoint inference only; excluded from strict private-training evidence due to TRANSFER/SVO filename collision and commit context' if official else 'Reduced-budget frozen evaluation; no convergence or altruism claim',
        source_commit=protocol['source_commit'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        task=task,seeds=seeds,steps_per_episode=1000,
        intervention='disable_all_cleaning' if no_clean else 'none',
        rng='One batched action key as in author shared-policy evaluation' if official else 'Separate sequential per-agent action keys, matching author evaluation; training uses shared keys',
        metric_note='Returns are scaled environment rewards; clean actions count attempts, not effective or altruistic contribution',rows=rows)
    (outdir/f'{task}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
