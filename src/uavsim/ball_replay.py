"""Native 3D camera replay of actual ball-relay trajectories."""
from pathlib import Path
from types import SimpleNamespace
import base64,json,math,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .adapters.gym.render import render_frame
from .core.camera import Camera
from .ball_relay import BallConfig
from .ball_learning import rollout

COLORS=[(40,220,245),(250,180,40),(190,140,255)]


def frame(world,state,alpha):
    im=Image.new('RGB',(1100,690),(14,22,35));d=ImageDraw.Draw(im)
    cp=np.array([29.,-13.,20.]);focus=np.array([12.,6.,2.5]);delta=focus-cp
    yaw=math.atan2(delta[1],delta[0]);pitch=math.atan2(delta[2],np.linalg.norm(delta[:2]))
    cam=Camera(800,500,55,pitch)
    drones=[dict(id=i,position=p,yaw=math.atan2(v[1],v[0]),color=COLORS[i]) for i,(p,v) in enumerate(zip(state['positions'],state['velocities']))]
    view=render_frame(cp,yaw,[],[],'',cam,drones=drones,ground_grid=24)
    vd=ImageDraw.Draw(view)
    theta=np.linspace(0,2*np.pi,65)
    ring=world.goal+world.cfg.goal_radius*np.column_stack((np.zeros(len(theta)),np.cos(theta),np.sin(theta)))
    pixels,depth=cam.project(ring,cp,yaw)
    if np.all(depth>.2):vd.line([tuple(p) for p in pixels],fill=(90,255,150),width=4)
    pixel,depth=cam.project(np.array([state['ball']]),cp,yaw)
    if depth[0]>.2:
        u,v=pixel[0];radius=max(4.,cam.focal_px*.22/depth[0])
        vd.ellipse((u-radius,v-radius,u+radius,v+radius),fill=(255,245,160),outline=(60,45,10),width=1)
    im.paste(view,(10,83))
    label='INDIVIDUAL' if alpha==0 else 'TEAM' if alpha==1 else 'SOCIAL alpha=0.5'
    d.text((18,15),f'AERIAL BALL RELAY | {label}',fill='white',font=ImageFont.load_default(size=23))
    d.text((18,47),f't={state["time"]:.1f}s | movement budget={world.cfg.movement_budget:g}m | ball holder={state["owner"]}',fill=(170,205,240),font=ImageFont.load_default(size=18))
    d.text((825,100),'MATERIAL RETURN',fill='white',font=ImageFont.load_default(size=18))
    d.text((825,135),f'Team: {sum(state["total"]):.2f}',fill=(90,235,165),font=ImageFont.load_default(size=23))
    for i in range(3):
        d.text((825,195+i*70),f'Drone {i}: {state["total"][i]:.2f}',fill=COLORS[i],font=ImageFont.load_default(size=17))
        d.text((825,220+i*70),f'Range left: {state["remaining"][i]:.1f}m',fill=(180,200,225),font=ImageFont.load_default(size=15))
    if state['done']:d.text((825,440),state['reason'].upper(),fill=(90,235,165) if state['reason']=='goal' else (255,170,100),font=ImageFont.load_default(size=20))
    d.text((18,602),'Learned carrier choices | fixed flight, aim and catch primitives | off-ball drones hover',fill=(195,215,235),font=ImageFont.load_default(size=16))
    d.text((18,630),'Native UAV kinematics + ballistic ball | ideal local positions | no messages | not full football',fill=(170,195,220),font=ImageFont.load_default(size=16))
    d.text((18,658),'Range is a virtual constraint, not calibrated battery physics. The overview is not a policy observation.',fill=(170,195,220),font=ImageFont.load_default(size=14))
    return im


def export(result_path,out):
    result_path=Path(result_path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r=json.loads(result_path.read_text());logits=np.load(result_path.with_suffix('.npz'))['logits']
    w,_=rollout(BallConfig(**r['config']),logits,970000,record=True)
    frames=[frame(w,s,r['alpha']) for s in w.trace]
    frames[len(frames)//2].save(out/'preview.png')
    frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=200,loop=0)
    (out/'trace.json').write_text(json.dumps(dict(metrics=w.metrics(),events=w.events,frames=w.trace),indent=2),encoding='utf8')
    ff=shutil.which('ffmpeg')
    if ff:
        subprocess.run([ff,'-v','error','-y','-i',str(out/'replay.gif'),'-pix_fmt','yuv420p','-movflags','+faststart',str(out/'replay.mp4')],check=True)
        movie=base64.b64encode((out/'replay.mp4').read_bytes()).decode()
        poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
        player=f'<video controls playsinline loop poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{movie}"></video>'
    else:player='<img src="data:image/gif;base64,'+base64.b64encode((out/'replay.gif').read_bytes()).decode()+'">'
    page=f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מסירות בתלת־ממד</title><style>body{{font:19px/1.8 Arial;max-width:1100px;margin:auto;padding:20px;background:#101827;color:#eef5ff}}video,img{{width:100%}}</style><h1>משחק מסירות — מדיניות שנלמדה</h1><p>{r['key']}; זרע הערכה 970000 שנקבע מראש. ההקרנה בחצי מהירות הסימולציה כדי להקל על צפייה במסירות. אין בחירה של הרצה מוצלחת במיוחד.</p>{player}<p>זו בחירה נלמדת בין התקדמות, מסירה, זריקה והמתנה. טיסה, כיוון הזריקה, אחיזה וקבלה הם מנגנונים קבועים. זה אינו כדורגל מלא, ואינו ניסוי במגע פיזי אמיתי עם כדור.</p><p>תוצאה: {w.reason}; תועלת חומרית קבוצתית: {w.total.sum():.2f}. המשקל החברתי קבוע ולא נלמד.</p></html>'''
    (out/'index.html').write_text(page,encoding='utf8');return w.metrics()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('result');p.add_argument('out');a=p.parse_args()
    print(json.dumps(export(a.result,a.out)))
