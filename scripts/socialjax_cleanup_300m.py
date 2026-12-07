"""Paper-horizon private-reward CleanUp, sequential independent seed processes."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PLAN_PATH=ROOT/'docs/socialjax_cleanup_300m_protocol.json'
OUT=ROOT/'examples/socialjax_cleanup_300m_v1'


def main():
    plan=json.loads(PLAN_PATH.read_text())
    assert not OUT.exists(), 'Existing batch must be inspected; never silently restart long training'
    OUT.mkdir()
    provenance=dict(protocol=plan,protocol_sha256=hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        training_adapter_sha256=hashlib.sha256((ROOT/'scripts/socialjax_official_smoke.py').read_bytes()).hexdigest(),
        evaluation_sha256=hashlib.sha256((ROOT/'scripts/socialjax_frozen_eval.py').read_bytes()).hexdigest())
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='disabled')
    manifest=[]
    for seed in plan['training_seeds']:
        name=f'socialjax_private_300000000_seed{seed}_v1'
        folder=ROOT/'examples'/name
        assert not folder.exists(), f'Inspect existing seed before restart: {folder}'
        progress=dict(status='training',seed=seed,completed=manifest,total_seeds=3)
        (OUT/'progress.json').write_text(json.dumps(progress,indent=2))
        command=[sys.executable,str(ROOT/'scripts/socialjax_official_smoke.py'),
                 '--gpu-train','--independent','--task','cleanup','--steps','300000000','--seed',str(seed)]
        process=subprocess.Popen(command,cwd=ROOT,env=env)
        progress['pid']=process.pid
        (OUT/'progress.json').write_text(json.dumps(progress,indent=2))
        code=process.wait()
        if code:
            progress.update(status='failed',exit_code=code)
            (OUT/'progress.json').write_text(json.dumps(progress,indent=2))
            raise RuntimeError(f'Training seed{seed} failed with exit{code}; preserve partial outputs')
        protocol=json.loads((folder/'cleanup_protocol.json').read_text())
        result=json.loads((folder/'cleanup_result.json').read_text())
        cfg=protocol['executed_config']
        assert cfg['TOTAL_TIMESTEPS']==300000000 and cfg['SEED']==seed
        assert not cfg['PARAMETER_SHARING'] and not any(protocol['effective_reward_flags'].values())
        assert cfg['NUM_ENVS']==8 and cfg['NUM_MINIBATCHES']==16 and cfg['GAMMA']==.99
        assert result['parameters_finite'] and result['optimizer_steps']==[1200000]*7
        subprocess.run([sys.executable,str(ROOT/'scripts/socialjax_frozen_eval.py'),
                        'cleanup','--gpu','--run',name],cwd=ROOT,env=env,check=True)
        manifest.append(dict(seed=seed,directory=name,checkpoint_sha256=hashlib.sha256(
            (folder/'cleanup_params.msgpack').read_bytes()).hexdigest()))
    (OUT/'result.json').write_text(json.dumps(dict(status='All3 seeds trained and evaluated',
        runs=manifest,limits=plan['known_differences']),indent=2))
    (OUT/'progress.json').write_text(json.dumps(dict(status='completed',completed=manifest,total_seeds=3),indent=2))


if __name__=='__main__':main()
