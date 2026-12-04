"""Replay preselected learned-weight and direct-team models on the same world."""
import argparse,base64,json,shutil,subprocess
from pathlib import Path
import numpy as np
from uavsim.ball_relay import BallConfig
from uavsim.ball_learning import rollout
from uavsim.ball_replay import frame


p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
for condition in ('learned','fixed1_600'):
    path=a.root/f'budget6_seed411_{condition}.json';m=json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as ck:q=ck['logits']
    w,_=rollout(BallConfig(**m['config']),q,1030000,greedy=False,record=True)
    out=a.root/f'replay_{condition}';out.mkdir(exist_ok=True)
    frames=[frame(w,s,m['alpha']) for s in w.trace]
    frames[len(frames)//2].save(out/'preview.png')
    frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=200,loop=0)
    ff=shutil.which('ffmpeg')
    if not ff:raise RuntimeError('ffmpeg required')
    subprocess.run([ff,'-y','-v','error','-i',str(out/'replay.gif'),'-pix_fmt','yuv420p','-movflags','+faststart',str(out/'replay.mp4')],check=True)
    video=base64.b64encode((out/'replay.mp4').read_bytes()).decode();poster=base64.b64encode((out/'preview.png').read_bytes()).decode()
    label='משקל שנלמד בתהליך חיצוני לפי תפוקת הצוות' if condition=='learned' else 'תגמול קבוצתי ישיר במשקל קבוע 1'
    (out/'trace.json').write_text(json.dumps(dict(model=path.name,metrics=w.metrics(),events=w.events,frames=w.trace),indent=2),encoding='utf8')
    (out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>השוואת עיצוב תגמול</title><style>body{{font:19px/1.8 Arial;background:#101827;color:#eef5ff;max-width:1100px;margin:auto;padding:20px}}video{{width:100%}}</style><h1>{label}</h1><p>משקל {m['alpha']:.4f}; זרע תהליך 411 וזרע מבחן 1030000, שנבחרו מראש. מדיניות סטוכסטית ללא רעש חקירה נוסף. הסרטון בחצי מהירות.</p><video controls playsinline poster="data:image/png;base64,{poster}" src="data:video/mp4;base64,{video}"></video><p>תוצאה: {w.reason}; תועלת קבוצתית {w.total.sum():.3f}. אין כאן תפיסה נלמדת מתמונה או בקרת טיסה נלמדת. המשקל מוקפא בזמן הביצוע. למידתו החיצונית, כאשר קיימת, משתמשת במטרה קבוצתית מתוכננת ואינה מעידה על אלטרואיזם שהתפתח מעצמו.</p></html>''',encoding='utf8')
    print(path.name,w.reason,float(w.total.sum()),flush=True)
