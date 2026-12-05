"""Replay first prespecified training seed; select world only for horizon>=6.

World1300000 lasts one opportunity;1300001 is first evaluation world with>=6.
Selection is based only on exogenous horizon, not success/help behavior.
"""
from pathlib import Path
from types import SimpleNamespace
import base64,json,math,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from uavsim.personal_help import Config,route
from uavsim.personal_help_continuing import rollout
from uavsim.adapters.gym.render import render_frame
from uavsim.core.camera import Camera

ROOT=Path(__file__).resolve().parents[1]
COLORS=[(20,220,240),(250,180,35)]

def export(task,partner):
    path=ROOT/f'examples/personal_help_continuing_v1/{task}_continuing_memory1_{partner}_ep12000_seed611.json'
    data=json.loads(path.read_text());cfg=Config(**data['config']);q=np.load(path.with_suffix('.npy'))
    total,tr=rollout(cfg,q,1300001,partner=data['partner']);frames=[];running=np.zeros(2)
    for x in tr:
        i=x['actor'];a=x['action'];trajectory=route(task,'repeated',i,a)
        for s in trajectory[::2]:
            im=Image.new('RGB',(1100,680),(14,22,35));d=ImageDraw.Draw(im);font=ImageFont.load_default
            marks=[SimpleNamespace(position=np.array([xx,yy,1.]),label=label,render_size=.6,color=color) for xx,yy,label,color in
                [(6,7,'REFERENCE / BAY',COLORS[0]),(14,7,'REFERENCE / BAY',COLORS[1]),(6,13,'WORK',(80,210,100)),(14,13,'WORK',(80,210,100))]]
            drones=[dict(id=j,position=np.array(p),yaw=math.atan2(v[1],v[0]),color=COLORS[j]) for j,(p,v) in enumerate(zip(s['positions'],s['velocity']))]
            cam=np.array([27.,-9.,23.]);delta=np.array([10.,10.,2.])-cam
            view=render_frame(cam,math.atan2(delta[1],delta[0]),[],marks,'',Camera(800,510,60,math.atan2(delta[2],np.linalg.norm(delta[:2]))),drones=drones,ground_grid=23)
            im.paste(view,(10,80));label='TWO LEARNERS' if partner=='selfplay' else 'LEARNER 0 + SCRIPTED RECIPROCAL 1'
            d.text((20,12),f'PERSONAL REWARDS ONLY | {task.upper()}',fill='white',font=font(size=23))
            d.text((20,45),label,fill=(170,210,245),font=font(size=19))
            d.text((825,100),f'Encounter {x["t"]+1}',fill='white',font=font(size=21))
            d.text((825,135),f'Option time {s["time"]:.1f}s',fill='white',font=font(size=17))
            d.text((825,185),f'Agent {i}: '+('HELP' if a else 'OWN WORK'),fill=COLORS[i],font=font(size=19))
            for j in (0,1):d.text((825,240+45*j),f'{j} return: {running[j]:.1f}',fill=COLORS[j],font=font(size=19))
            d.text((20,610),'Each encounter resets; option trajectories use native 3D dynamics. Playback 5x.',fill='white',font=font(size=17))
            d.text((20,640),'Abstract task rules: no collision simulation, visual perception or SLAM. Not learned altruism.',fill=(175,205,230),font=font(size=16))
            frames.append(im)
        running+=x['reward']
    out=ROOT/f'examples/personal_help_summary/replay_{task}_{partner}';out.mkdir(parents=True,exist_ok=True)
    frames[len(frames)//2].save(out/'preview.png')
    frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    subprocess.run([shutil.which('ffmpeg'),'-y','-v','error','-i',str(out/'replay.gif'),'-movflags','+faststart','-pix_fmt','yuv420p',str(out/'replay.mp4')],check=True)
    payload=base64.b64encode((out/'replay.mp4').read_bytes()).decode();poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
    title=('ויתור על חלון מעבר' if task=='passage' else 'נקודת ייחוס למיפוי')+' — '+('שני לומדים' if partner=='selfplay' else 'לומד ושותף הדדי מתוכנת')
    (out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>body{{font:19px/1.8 Arial;max-width:1100px;margin:auto;padding:20px;background:#101827;color:#eef5ff}}video{{width:100%}}a{{color:#9bd1ff}}</style><h1>{title}</h1><p>תגמול אישי בלבד. {'שתי המדיניויות נלמדו בנפרד.' if partner=='selfplay' else 'רחפן 0 למד; רחפן 1 מתוכנת להחזיר עזרה. אין לייחס את התנהגות השותף ללמידה.'}</p><video controls playsinline poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{payload}"></video><p>תנועה בדינמיקת התלת־ממד המקורית. כל מפגש מאותחל מחדש; אין טיסה רציפה בין המפגשים. המודל בודק תמריצים ואינו מדמה ניווט מלא או SLAM. מואץ פי חמישה בקירוב.</p><p>זרע אימון 611; עולם 1300001 — הראשון ברשימת ההערכה שאורכו לפחות שישה מפגשים, בחירה לפי אורך בלבד. תועלות אישיות בסיום: {total.tolist()}.</p><a href="../index.html">חזרה לתוצאות</a></html>''',encoding='utf8')
    (out/'trace.json').write_text(json.dumps(dict(model=path.name,seed=1300001,total=total.tolist(),decisions=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in x.items()} for x in tr]),indent=2),encoding='utf8')
    print(task,partner,total,flush=True)

if __name__=='__main__':
    for task in ('passage','mapping'):
        for partner in ('selfplay','reciprocal'):export(task,partner)
