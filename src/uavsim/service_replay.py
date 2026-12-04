"""Native camera renders of recorded trained service-game trajectories."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import base64,html,json,math,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .adapters.gym.render import render_frame
from .core.camera import Camera
from .service_game import ServiceConfig,rollout

COLORS=[(20,220,240),(250,180,35),(190,130,255),(250,100,120),(100,235,130),(105,165,255)]


def frame(world,state,alpha):
    im=Image.new('RGB',(1100,690),(14,22,35));d=ImageDraw.Draw(im)
    marks=[]
    for i,(job,switch) in enumerate(zip(world.job,world.switch)):
        for p,color,label in [(job,(50,220,120) if state['power'][i]>0 else (220,85,75),'J'),
                               (switch,(245,180,45),'S')]:
            marks.append(SimpleNamespace(position=p-np.array([0,0,.8]),label=f'{label}{i}',
                render_size=.45,color=color))
    drones=[dict(id=i,position=p,yaw=math.atan2(v[1],v[0]),color=COLORS[i%len(COLORS)] if alive else (100,100,100))
        for i,(p,v,alive) in enumerate(zip(state['positions'],state['velocity'],state['alive']))]
    n=world.cfg.agents
    cam_pos=np.array([28.,-12.,24.+max(n-6,0)])
    focus=np.array([10.,n+1.,1.5]);delta=focus-cam_pos
    yaw=math.atan2(delta[1],delta[0]);pitch=math.atan2(delta[2],np.linalg.norm(delta[:2]))
    view=render_frame(cam_pos,yaw,[],marks,'',Camera(800,500,65,pitch),drones=drones,ground_grid=max(24,2*n+2))
    im.paste(view,(10,83))
    d.text((18,14),f'NATIVE 3D | {world.cfg.task.upper()} SERVICE | {n} DRONES',fill='white',font=ImageFont.load_default(size=22))
    label='Individual reward' if alpha==0 else 'Team reward' if alpha==1 else 'Social preference'
    d.text((18,45),f'{label}, alpha={alpha:g} | t={state["time"]:.1f}s | round {min(state["round"]+1,world.cfg.rounds)}/{world.cfg.rounds}',fill=(180,210,240),font=ImageFont.load_default(size=18))
    d.text((830,90),'MATERIAL RETURN',fill='white',font=ImageFont.load_default(size=18))
    d.text((830,120),f'Team: {sum(state["total"]):.1f}',fill=(80,235,160),font=ImageFont.load_default(size=22))
    for i in range(n):
        label=f'{i}: {state["total"][i]:5.1f}  '+('OFFLINE' if not state['alive'][i] else 'SERVICE' if state['actions'][i] else 'INSPECT')
        d.text((830,161+24*i),label,fill=COLORS[i%6],font=ImageFont.load_default(size=15))
    d.text((18,600),'Orange stations: maintenance switches | green/red: inspection station available/unavailable',fill=(210,220,235),font=ImageFont.load_default(size=16))
    d.text((18,627),'Learned high-level Q policy | fixed flight controller and lanes | ideal visible lamps | no radio',fill=(170,195,220),font=ImageFont.load_default(size=16))
    d.text((18,654),'First-order flight model, abstract service dependency; not aerodynamic or physical maintenance validation.',fill=(170,195,220),font=ImageFont.load_default(size=14))
    return im


def export(result_path,out,loss_agent=None,loss_round=2,seed=910000):
    result_path=Path(result_path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r=json.loads(result_path.read_text(encoding='utf8'))
    q=np.load(result_path.with_suffix('.npy'))
    cfg=ServiceConfig(**r['config'])
    if loss_agent is not None:
        if not 0<=loss_agent<cfg.agents or not 0<=loss_round<cfg.rounds:raise ValueError('Invalid failure event')
        cfg=replace(cfg,loss_agent=loss_agent,loss_round=loss_round)
    w,_=rollout(cfg,q,seed,record=True)
    frames=[frame(w,s,r['alpha']) for s in w.trace]
    frames[len(frames)//3].save(out/'preview.png')
    frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    (out/'trace.json').write_text(json.dumps(dict(metrics=w.metrics(),frames=w.trace,decisions=w.history),indent=2),encoding='utf8')
    ff=shutil.which('ffmpeg')
    if ff:
        subprocess.run([ff,'-y','-v','error','-i',str(out/'replay.gif'),'-movflags','+faststart','-pix_fmt','yuv420p',str(out/'replay.mp4')],check=True)
        data=base64.b64encode((out/'replay.mp4').read_bytes()).decode()
        player=f'<video controls playsinline loop src="data:video/mp4;base64,{data}"></video>'
    else:
        data=base64.b64encode((out/'replay.gif').read_bytes()).decode();player=f'<img src="data:image/gif;base64,{data}">'
    body=f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>למידת שירות בתלת־ממד</title>
<style>body{{font:19px/1.8 Arial;background:#101827;color:#eef4ff;max-width:1100px;margin:auto;padding:20px}}video,img{{width:100%}}a{{color:#90caff}}</style>
<h1>מדיניות שנלמדה — שירות בתלת־ממד</h1><p>{html.escape(r['key'])}. זרע הערכה: {seed}. נגן מואץ בערך פי 10; שעון ההדמיה מופיע בתמונה.</p><p>{'ללא אובדן סוכן.' if loss_agent is None else f'רחפן {loss_agent} מושבת בזמן {loss_round*cfg.seconds_per_round:g} שניות. אפור מסמן השבתה מופשטת; אין סימולציה של נפילה. המדיניות לא אומנה על השבתות.'}</p>{player}
<p>נלמדה בחירה בין שירות לבדיקה באמצעות Q-learning. המשקל החברתי קבוע, בקר הטיסה קבוע ואין תפיסה נלמדת מתמונה. זהו ניסוי מנגנון במשימת שירות מופשטת, לא אימון אלטרואיזם עצמאי ולא שחזור מאמר.</p>
<p>תועלת חומרית קבוצתית: {w.total.sum():.1f}; בדיקות שהושלמו: {w.jobs.sum()}; פעולות שירות: {w.services.sum()}.</p></html>'''
    (out/'index.html').write_text(body,encoding='utf8')
    return w.metrics()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('result');p.add_argument('out')
    p.add_argument('--loss-agent',type=int);p.add_argument('--loss-round',type=int,default=2)
    p.add_argument('--seed',type=int,default=910000);a=p.parse_args()
    print(json.dumps(export(a.result,a.out,a.loss_agent,a.loss_round,a.seed)))
