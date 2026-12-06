from pathlib import Path
import json,hashlib,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/SocialJax_v1_1_0'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()=='ac976f2911a2831760b53ac89a5c4229b1c6e12d'
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=SOURCE,text=True).strip()
checked=[]
for family in ['socialjax_official_smoke_v1','socialjax_independent_smoke_v1','socialjax_independent_episode_check_v1','socialjax_gpu_feasibility_v1']:
    for task in ['cleanup','harvest_open']:
        directory=ROOT/'examples'/family
        resultfile=directory/f'{task}_result.json'
        if not resultfile.exists():continue
        p=json.loads((directory/f'{task}_protocol.json').read_text())
        r=json.loads(resultfile.read_text())
        cfg=p['executed_config']
        assert cfg['ENV_KWARGS']['shared_rewards'] is False
        assert cfg['ENV_KWARGS']['num_agents']==7
        assert p['code_sha256']==hashlib.sha256((SOURCE/f'algorithms/IPPO/ippo_cnn_{task}.py').read_bytes()).hexdigest()
        gpu='gpu_feasibility' in family
        assert all(('cuda' if gpu else 'cpu') in x.lower() for x in p['devices'])
        if gpu:
            assert not any(p['effective_reward_flags'].values())
            assert cfg['PARAMETER_SHARING'] is False
            assert np.asarray(r['final_returned_episode_returns']).shape==(8,7)
            assert np.all(np.asarray(r['final_returned_episode_lengths'])==1000)
        steps=int(cfg['TOTAL_TIMESTEPS']//cfg['NUM_ENVS']//cfg['NUM_STEPS'])*cfg['UPDATE_EPOCHS']*cfg['NUM_MINIBATCHES']
        assert np.all(np.asarray(r['optimizer_steps'])==steps)
        assert all(np.isfinite(v).all() for v in map(np.asarray,r['metrics'].values()))
        assert (directory/f'{task}_params.msgpack').stat().st_size>10000
        episodes=float(sum(r['metrics']['returned_episode'])*cfg['NUM_STEPS']*cfg['NUM_ENVS'])
        if gpu:
            assert abs(episodes-16)<1e-4,(task,episodes)
        elif 'episode_check' in family:
            assert abs(episodes-4)<1e-5,(task,episodes)
        else:assert episodes==0
        checked.append(dict(family=family,task=task,completed_environment_episodes=round(episodes),status='passed'))
(ROOT/'examples/socialjax_official_smoke_v1/verification.json').write_text(json.dumps(checked,indent=2))
print(json.dumps(checked))
