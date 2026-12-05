from pathlib import Path
from types import SimpleNamespace
import argparse,base64,json,math,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from uavsim.persistent_facility import Config,rollout,scripted
from uavsim.adapters.gym.render import render_frame
from uavsim.core.camera import Camera
from uavsim.service_replay import COLORS

ROOT=Path(__file__).resolve().parents[1]

def export(n,alpha,script=False,source_override=None,world_seed=1600000,out_root=None):
    root=out_root or ROOT/'examples/persistent_facility_v1'
    source=source_override or root/f'n{n}_shared_alpha{alpha}_gamma0.99_activity1_seed801.json'
    d=json.loads(source.read_text());cfg=Config(**d['config']);q=np.load(source.with_suffix('.npy'))
    w=scripted(cfg,world_seed,480,'threshold',True) if script else rollout(cfg,q,world_seed,480,True)
    frames=[]
    for s in w.trace[::4]:
        im=Image.new('RGB',(1120,720),(14,22,35));draw=ImageDraw.Draw(im);font=ImageFont.load_default
        boxes=[];marks=[]
        for i,p in enumerate(s['positions']):
            boxes.append(SimpleNamespace(center=np.array(p),half=np.array([.45,.35,.4]),color=COLORS[i]))
            marks.append(SimpleNamespace(position=np.array(p)+[0,0,.65],label=str(i),render_size=.12,color=COLORS[i]))
        for i in range(n):
            for p,label,color in [(w.home[i],'LOAD',(70,170,240)),(w.job[i],'DELIVER',(80,210,110)),(w.station[i],'SERVICE',(245,180,40))]:
                marks.append(SimpleNamespace(position=p-[0,0,.3],label=f'{label}{i}',render_size=.3,color=color))
        cam=np.array([27.,-12.,23.+max(n-3,0)]);focus=np.array([9.,n+2.,.5]);delta=focus-cam
        view=render_frame(cam,math.atan2(delta[1],delta[0]),boxes,marks,'',Camera(820,540,65,math.atan2(delta[2],np.linalg.norm(delta[:2]))),ground_grid=25)
        im.paste(view,(10,80));label='SCRIPTED threshold scheduler' if script else f'LEARNED '+('own rewards only' if alpha==0 else f'social weight {alpha}')
        draw.text((20,12),f'PERSISTENT SHARED FACILITY | {n} MOBILE ROBOTS',fill='white',font=font(size=24))
        draw.text((20,45),f'{label} | t={s["time"]}s',fill=(175,210,245),font=font(size=20))
        draw.text((845,85),f'Obstruction {s["dirt"][0]:.1f}/6',fill=(245,180,40),font=font(size=18))
        draw.text((845,115),f'Return {sum(s["total"]):.1f}',fill='white',font=font(size=19))
        names=['READY','DELIVERY','RETURN','CLEANING']
        for i in range(n):
            y=155+65*i;draw.text((845,y),f'{i}: {names[s["phase"][i]]}',fill=COLORS[i],font=font(size=17))
            draw.text((845,y+23),f'Jobs{s["jobs"][i]} Clean{s["cleans"][i]}',fill='white',font=font(size=16))
        draw.text((20,640),'Continuous native positions and resource state; no reset after delivery. Playback40x.',fill='white',font=font(size=17))
        draw.text((20,672),'Ground mobile robots; prescribed lanes/handling. No contact mechanics or collision simulation.',fill=(175,205,230),font=font(size=16))
        frames.append(im)
    key=f'replay_n{n}_'+('scripted' if script else f'alpha{alpha}');out=root/key;out.mkdir(exist_ok=True)
    frames[len(frames)//2].save(out/'preview.png');frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    subprocess.run([shutil.which('ffmpeg'),'-y','-v','error','-i',str(out/'replay.gif'),'-movflags','+faststart','-pix_fmt','yuv420p',str(out/'replay.mp4')],check=True)
    video=base64.b64encode((out/'replay.mp4').read_bytes()).decode();poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
    title=f'{n} רובוטים — '+('מתזמן כתוב מראש' if script else 'תגמול אישי בלבד' if alpha==0 else f'משקל חברתי {alpha}')
    (out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>body{{font:19px/1.8 Arial;max-width:1120px;margin:auto;padding:20px;background:#101827;color:#eef4ff}}video{{width:100%}}a{{color:#9bd1ff}}</style><h1>{title}</h1><p>{'בקר ייחוס עם מידע גלובלי; לא למידה.' if script else 'נלמדה מדיניות החלטות. בקר התנועה קבוע; אין בונוס על עצם הניקוי.'} תחזוקה עולה זמן ומשאב, ומשנה את זמינות המשלוחים העתידית.</p><video controls playsinline poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{video}"></video><p>זרע אימון {d['seed']} ועולם {world_seed}: הזרעים הראשונים שהוגדרו בניסוי, ללא בחירת הרצה מוצלחת. 480 שניות מוצגות בהאצה פי40. המיקום ומצב התשתית רציפים; כל משלוח אינו מתחיל עולם חדש. זהו מודל רובוטים קרקעיים מופשט, לא הדמיית תיקון פיזי ברחפנים.</p><p>משלוחים: {int(w.jobs.sum())}; ניקויים שהתחילו: {int(w.cleans.sum())}; תועלות אישיות: {[round(float(x),1) for x in w.total]}.</p><a href="../index.html">חזרה לדוח</a></html>''',encoding='utf8')
    (out/'trace.json').write_text(json.dumps(dict(metrics=w.metrics(),frames=w.trace,events=w.events),indent=2),encoding='utf8');print(key,w.metrics()['team_return'],flush=True)

if __name__=='__main__':
    for n in (3,6):
        for alpha in (0,1):export(n,alpha)
        export(n,0,True)
