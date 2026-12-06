"""First prespecified source/world event; never selected by counterfactual outcome."""
import base64,json,math,shutil,subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from uavsim.directed_history_probe import search
from uavsim.directed_facility import choose,WAIT,WORK
from uavsim.persistent_facility import IDLE
from uavsim.adapters.gym.render import render_frame
from uavsim.core.camera import Camera
from uavsim.service_replay import COLORS

ROOT=Path('examples/directed_history_probe_v1')


def main():
    # First declared selector/source/world, then lowest eligible actor.
    d=json.loads((ROOT/'random_1301_world4500000.json').read_text());q=np.load(d['source'])
    found,_=search(q,d['world'],'random');actor=min(found);start,memory,first,context,margin=found[actor]
    case=next(c for c in d['cases'] if c['actor']==actor)
    seeds=np.random.default_rng(np.random.SeedSequence([4600000,d['world'],actor,0])).integers(0,2**63-1,size=(3840,6),dtype=np.int64)
    worlds=[]
    for name,forced in [('service',int(first[actor])),('work',WORK)]:
        w=deepcopy(start);mem=deepcopy(memory);w.record=True;w.trace=[];w.events=[];w.snapshot()
        for t in range(500):
            ready=np.flatnonzero(w.phase==IDLE)
            if t==0:a=first.copy();a[actor]=forced
            else:
                a=np.full(6,WAIT)
                for i in ready:a[i],_=choose(q[:,mem.context(w,i)],w,i,np.random.default_rng(int(seeds[t,i])),'random')
            for i in ready:mem.start(w,i,a[i])
            w.step(a)
        expected=next(r['metrics'] for r in case['runs'][0]['arms'][name] if r['horizon']==500)
        assert w.metrics()==expected;worlds.append(w)
    out=ROOT/'replay_comparison';out.mkdir(exist_ok=True);frames=[]
    cam=np.array([27.,-12.,26.]);focus=np.array([9.,8.,.5]);delta=focus-cam
    camera=Camera(670,430,65,math.atan2(delta[2],np.linalg.norm(delta[:2])))
    for t in range(0,501,4):
        im=Image.new('RGB',(1380,660),(14,22,35));draw=ImageDraw.Draw(im);font=ImageFont.load_default
        draw.text((20,10),f'SAME INITIAL WORLD + MEMORY | actor {actor} | relative t={t}s',fill='white',font=font(size=24))
        for col,(w,label) in enumerate(zip(worlds,['SERVICE chosen by learned policy','WORK single-action alternative'])):
            s=w.trace[t];x=10+col*690;boxes=[];marks=[]
            for i,p in enumerate(s['positions']):
                boxes.append(SimpleNamespace(center=np.array(p),half=np.array([.45,.35,.4]),color=COLORS[i]))
                marks.append(SimpleNamespace(position=np.array(p)+[0,0,.65],label=str(i),render_size=.12,color=COLORS[i]))
            for i in range(6):
                for p,l,c in [(w.home[i],'L',(70,170,240)),(w.job[i],'D',(80,210,110)),(w.stations[i],'S',(245,180,40))]:
                    marks.append(SimpleNamespace(position=p-[0,0,.3],label=f'{l}{i}',render_size=.3,color=c))
            draw.text((x+10,55),label,fill=(190,215,245),font=font(size=21))
            view=render_frame(cam,math.atan2(delta[1],delta[0]),boxes,marks,'',camera,ground_grid=25);im.paste(view,(x,95))
            gain=np.array(s['total'])-start.total
            draw.text((x+10,535),f'Actor return change: {gain[actor]:.1f} | Others: {gain.sum()-gain[actor]:.1f}',fill='white',font=font(size=20))
            draw.text((x+10,570),f'Own route load: {s["dirt"][actor]:.2f} | Initial: {start.dirt[actor]:.2f}',fill=COLORS[actor],font=font(size=20))
        draw.text((20,620),'Ground robots; native motion, abstract service. No flight/contact physics. Playback40x. One illustrative replicate.',fill='white',font=font(size=18));frames.append(im)
    frames[len(frames)//2].save(out/'preview.png');frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    subprocess.run([shutil.which('ffmpeg'),'-y','-v','error','-i',str(out/'replay.gif'),'-movflags','+faststart','-pix_fmt','yuv420p',str(out/'replay.mp4')],check=True)
    video=base64.b64encode((out/'replay.mp4').read_bytes()).decode();poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
    (out/'trace.json').write_text(json.dumps(dict(source=d['source'],world=d['world'],actor=actor,context=context,margin=margin,replicate=0,branches=[dict(metrics=w.metrics(),frames=w.trace,events=w.events) for w in worlds])))
    (out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שירות מול עבודה</title><style>body{{font:19px/1.8 Arial;max-width:1200px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}}video{{width:100%}}a{{color:#174c9b}}</style><h1>אותו מצב: לתת שירות או לעבוד?</h1><p>משמאל הפעולה שהמדיניות בחרה, ומימין החלפת הפעולה היחידה בעבודה. בשני הענפים שוכפלו העולם והזיכרון, וכל החלטה מאוחרת מבוצעת לפי המדיניות הקפואה. העבודה האישית הייתה אפשרית.</p><video controls playsinline poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{video}"></video><p>נבחרו מראש השיטה האקראית, זרע המקור הראשון 1301 והעולם הראשון 4500000; מבין המצבים המתאימים נבחר הרובוט בעל המספר הנמוך ביותר ({actor}). אין בחירה לפי תוצאה. מוצגות 500 שניות אחרי הפעולה, בהאצה פי 40, מהמשך אקראי אחד מתוך שלושה שנבדקו. המדדים אומתו מול נתוני הניסוי.</p><p>אלה רובוטים קרקעיים בתנועה תלת־ממדית עם שירות מופשט, לא רחפנים או פיזיקת תיקון. אין להסיק מהסרטון הבודד על אלטרואיזם.</p><a href="../index.html">כל התוצאות והגבולות</a></html>''',encoding='utf8')
    print('comparison video verified against stored branches',actor,flush=True)


if __name__=='__main__':main()
