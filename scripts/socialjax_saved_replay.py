"""Replay stored actions with exact evaluator RNG; no inference or policy edits."""
from pathlib import Path
import os
import sys
import json
import hashlib
import copy
os.environ['JAX_PLATFORMS']='cuda,cpu' if '--gpu' in sys.argv else 'cpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'research/external/SocialJax_v1_1_0'))
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import socialjax
from socialjax_reward_audit import require_private_reward

OUT=ROOT/'examples/socialjax_saved_replay_v2'
FRAMES=ROOT.parent/'research/socialjax_replay_frames_v2'
assert not OUT.exists() or not any(OUT.iterdir()), 'Never overwrite replay artifacts'
assert not FRAMES.exists() or not any(FRAMES.iterdir()), 'Never overwrite replay frames'
OUT.mkdir(exist_ok=True);FRAMES.mkdir(exist_ok=True)
world=27001  # First world of the predeclared evaluation set, all training seeds.
budget=8000000
records=[];traces=[]
config=json.loads((ROOT/f'examples/socialjax_private_{budget}_seed30_v1/cleanup_protocol.json').read_text())['executed_config']
env=socialjax.make(config['ENV_NAME'],**config['ENV_KWARGS'])
require_private_reward(env)

@jax.jit
def replay(actions):
    key,reset_key=jax.random.split(jax.random.PRNGKey(world))
    _,state=env.reset(reset_key)
    def step(carry,action):
        key,state=carry
        # Preserve seven action-sampling key splits even though actions are stored.
        for _ in range(7):key,_=jax.random.split(key)
        key,step_key=jax.random.split(key)
        _,next_state,reward,done,_=env.step(step_key,state,action)
        return (key,next_state),(state,jnp.asarray(reward),done['__all__'])
    return jax.lax.scan(step,(key,state),actions)[1]

for seed in [30,31,32]:
    base=ROOT/f'examples/socialjax_private_{budget}_seed{seed}_v1'
    protocol=json.loads((base/'cleanup_protocol.json').read_text())
    assert protocol['executed_config']['ENV_KWARGS']==config['ENV_KWARGS']
    path=base/f'eval/cleanup_{world}_trained_{budget}.npz'
    with np.load(path) as saved:
        actions=saved['actions'].copy();expected=saved['rewards'].copy();dones=saved['dones'].copy()
    states,rewards,actual_dones=jax.device_get(replay(jnp.asarray(actions)))
    assert np.array_equal(rewards,expected) and np.array_equal(actual_dones,dones)
    traces.append((states,rewards))
    records.append(dict(training_seed=seed,world=world,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exact_reward_and_terminal_replay=True,private_returns=rewards.sum(0).tolist()))
    print('Exact saved trajectory replay verified',seed,flush=True)
renderer=copy.copy(env)
# Only the renderer copy changes; simulation was already verified in full.
# Python tile membership tests must not launch GPU operations per pixel/tile.
renderer._agents=np.asarray(env._agents)
renderer.PLAYER_COLOURS=np.asarray(env.PLAYER_COLOURS)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
for frame,t in enumerate(range(0,1000,4)):
    canvas=Image.new('RGB',(1200,560),'#f3f6fb');draw=ImageDraw.Draw(canvas)
    draw.text((16,12),f'CleanUp | private rewards only | 8M training steps | world {world} | step {t}/1000',font=font,fill='#172536')
    for col,((states,rewards),record) in enumerate(zip(traces,records)):
        state=jax.tree.map(lambda a:a[t],states)
        rendered=Image.fromarray(renderer.render(state))
        rendered.thumbnail((384,400),Image.Resampling.NEAREST)
        x=col*400+8
        canvas.paste(rendered,(x+(384-rendered.width)//2,70))
        values=rewards[:t].sum(0)
        draw.text((x,43),f'Training seed {record["training_seed"]} | return so far {values.sum():.0f}',font=font,fill='#172536')
        draw.text((x,480),'Agent returns: '+', '.join(f'{v:.0f}' for v in values),font=small,fill='#172536')
    draw.text((16,520),'Official 2D benchmark renderer; not a drone flight. All three seeds shown; no best-run selection.',font=small,fill='#172536')
    canvas.save(FRAMES/f'{frame:04d}.png')
    if frame==0:
        previous=ROOT/'examples/socialjax_saved_replay_v1/preview_0000.png'
        assert np.array_equal(np.asarray(canvas),np.asarray(Image.open(previous))), 'Renderer optimization changed first frame'
    if frame in [0,125,249]:canvas.save(OUT/f'preview_{frame:04d}.png')
    if frame%50==0:print('Rendered frame',frame,flush=True)
(OUT/'replay_verification.json').write_text(json.dumps(dict(records=records,frames=250,fps=10,
    frame_stride=4,states='Before each shown action; final terminal transition is verified but not pictured',
    source_commit=protocol['source_commit'],platform=jax.default_backend(),
    first_frame_pixel_identical_to_original_renderer=True,
    renderer_change='Shallow renderer copy with agent IDs and colours converted to NumPy after all simulation replays verified',
    selection='First declared world27001; allthree training seeds; fixed8M final policies',
    limitations=['Action replay, not new learned-policy evaluation','One illustrative world, not statistical evidence','2D social dilemma benchmark, not3D robotics']),indent=2))
print('REPLAY_FRAMES_COMPLETE',flush=True)
