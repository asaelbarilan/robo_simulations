"""Native-camera replay for scripted or learned charging policies."""
from pathlib import Path
from types import SimpleNamespace
import base64,json,math,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .adapters.gym.render import render_frame
from .core.camera import Camera
from .service_replay import COLORS
from .charging_game import ChargingConfig,rollout_script
from .charging_learning import rollout


def frame(world,state,label):
    im=Image.new('RGB',(1100,700),(14,22,35));d=ImageDraw.Draw(im)
    marks=[]
    for i,p in enumerate(world.jobs):
        marks.append(SimpleNamespace(position=p-np.array([0,0,.6]),label=f'J{i}',render_size=.5,color=(70,205,120)))
    for i,p in enumerate(world.pads):
        marks.append(SimpleNamespace(position=p-np.array([0,0,.3]),label=f'C{i}',render_size=.6,color=(250,180,40)))
    drones=[dict(id=i,position=np.array(p),yaw=math.atan2(v[1],v[0]),color=COLORS[i%6] if alive else (100,100,100))
        for i,(p,v,alive) in enumerate(zip(state['positions'],state['velocity'],state['alive']))]
    cam=np.array([42.,-12.,34.]);focus=np.array([14.,14.,1.]);delta=focus-cam
    view=render_frame(cam,math.atan2(delta[1],delta[0]),[],marks,'',
        Camera(800,520,60,math.atan2(delta[2],np.linalg.norm(delta[:2]))),drones=drones,ground_grid=30)
    im.paste(view,(10,80))
    font=ImageFont.load_default
    d.text((18,12),f'NATIVE 3D DELIVERY | {world.cfg.agents} DRONES | {world.cfg.ports} CHARGING PORTS',fill='white',font=font(size=23))
    d.text((18,45),f'{label} | t={state["time"]:.1f}s',fill=(175,210,245),font=font(size=19))
    d.text((825,90),f'Team return: {sum(state["total"]):.1f}',fill=(100,235,160),font=font(size=19))
    names=['STAGING','DELIVERY','RETURN','TO DOCK','CHARGING']
    for i in range(world.cfg.agents):
        y=130+66*i;status=names[state['phase'][i]] if state['alive'][i] else 'DEPLETED'
        d.text((825,y),f'{i}: {status}',fill=COLORS[i%6],font=font(size=16))
        d.text((825,y+20),f'Battery {state["battery"][i]:.1f}/{world.cfg.capacity:g}',fill='white',font=font(size=15))
        d.text((825,y+39),f'Jobs {state["deliveries"][i]} | value {world.values[i]:g}',fill=(190,205,220),font=font(size=15))
    d.text((18,617),'Green: delivery destinations | orange: exclusive charging docks | grey: depleted',fill=(210,225,240),font=font(size=17))
    d.text((18,645),'Fixed 3D route controller; abstract energy model; no radio; ideal local public lamps.',fill=(180,205,230),font=font(size=16))
    d.text((18,674),'Not calibrated UAV battery physics, collision avoidance or a claim of learned altruism.',fill=(180,205,230),font=font(size=15))
    return im


def export(out,cfg=None,seed=1010000,threshold=.4,model=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if model:
        model=Path(model);r=json.loads(model.read_text());cfg=ChargingConfig(**r['config'])
        with np.load(model.with_suffix('.npz')) as ck:q=ck['logits']
        w,_=rollout(cfg,q,seed,greedy=False,record=True);label=f'LEARNED sampled policy, fixed alpha={r["alpha"]:g}'
    else:
        w=rollout_script(cfg or ChargingConfig(),seed,threshold,record=True);label=f'SCRIPTED battery threshold {threshold:g} (not RL)'
    frames=[frame(w,s,label) for s in w.trace[::2]]
    frames[len(frames)//3].save(out/'preview.png')
    frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    ff=shutil.which('ffmpeg')
    if not ff:raise RuntimeError('ffmpeg required for video export')
    subprocess.run([ff,'-y','-v','error','-i',str(out/'replay.gif'),'-movflags','+faststart','-pix_fmt','yuv420p',str(out/'replay.mp4')],check=True)
    payload=base64.b64encode((out/'replay.mp4').read_bytes()).decode()
    poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
    (out/'trace.json').write_text(json.dumps(dict(metrics=w.metrics(),events=w.events,frames=w.trace),indent=2),encoding='utf8')
    (out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>משלוחים וטעינה משותפת</title><style>body{{font:19px/1.8 Arial;background:#101827;color:#edf4ff;max-width:1100px;margin:auto;padding:20px}}video{{width:100%}}</style><h1>רחפנים חולקים עמדת טעינה</h1><p>{'מדיניות שנלמדה; המשקל החברתי קבוע.' if model else 'בקר סף כתוב מראש, ללא למידה. זו בדיקת הסביבה, לא תוצאה על אלטרואיזם.'} שליטה בטיסה ובטעינה קבועה. צבע אפור מסמן התרוקנות סוללה מופשטת, לא נפילה מדומה.</p><video controls playsinline poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{payload}"></video><p>זרע קבוע מראש {seed}; {cfg.agents if cfg else 3} רחפנים. הסרטון מואץ בערך פי ארבעה; שעון הסימולציה מופיע בתמונה. הושלמו {w.deliveries.sum()} משלוחים, ונותרו פעילים {w.alive.sum()} רחפנים.</p><p>אין מודל התנגשויות או סוללה מכוילת. המטען מתיר שימוש בעמדה אחת לכל רחפן ומונע הזמנה כפולה; זהו מנגנון תשתית קבוע.</p></html>''',encoding='utf8')
    return w.metrics()
