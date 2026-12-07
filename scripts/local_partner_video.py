"""Render exact logged trajectories with the existing native 3D renderer."""
import base64
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from uavsim.adapters.gym.render import render_frame
from uavsim.core.camera import Camera
from uavsim.service_replay import COLORS

ROOT=Path(__file__).resolve().parents[1]/'examples/local_partner_v1'


def panel(data, frame, label):
    s=data['frames'][frame];n=len(s['positions'])
    im=Image.new('RGB',(800,650),(17,26,40));draw=ImageDraw.Draw(im)
    font=lambda size:ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
    boxes=[];marks=[]
    for i,p in enumerate(s['positions']):
        boxes.append(SimpleNamespace(center=np.array(p),half=np.array([.45,.35,.4]),color=COLORS[i]))
        marks.append(SimpleNamespace(position=np.array(p)+[0,0,.7],label=str(i),render_size=.15,color=COLORS[i]))
    for i in range(n):
        for key,text,color in [('home','HOME',(70,170,240)),('job','JOB',(80,210,110)),('stations','SERVICE',(245,180,40))]:
            marks.append(SimpleNamespace(position=np.array(data[key][i])-[0,0,.3],label=f'{text}{i}',render_size=.3,color=color))
    cam=np.array([25.,-12.,22.]);focus=np.array([9.,5.,.5]);d=focus-cam
    view=render_frame(cam,math.atan2(d[1],d[0]),boxes,marks,'',Camera(780,400,65,math.atan2(d[2],np.linalg.norm(d[:2]))),ground_grid=25)
    im.paste(view,(10,75));draw.text((20,12),label,fill='white',font=font(26))
    draw.text((20,47),f't={s["time"]}s | Jobs {sum(s["jobs"])} | Personal returns '+str([round(x,1) for x in s['total']]),fill='white',font=font(17))
    names=['READY','DELIVER','RETURN','SERVICE']
    for i in range(n):
        origin=np.array(s['positions'][i]);visible=[j for j,p in enumerate(s['positions']) if j!=i and np.linalg.norm(np.array(p)-origin)<=5]
        draw.text((20,485+34*i),f'Robot {i}: {names[s["phase"][i]]} | own load {s["dirt"][i]:.1f} | sees peers {visible}',fill=COLORS[i],font=font(19))
    draw.text((20,598),'Policy: local range 5m + own sensor + last seen history.',fill='white',font=font(18))
    draw.text((20,625),'Overview is for the viewer; robots do not receive it.',fill=(180,200,220),font=font(17))
    return im


def main():
    initial=json.loads((ROOT/'initial_trace.json').read_text());trained=json.loads((ROOT/'trained_trace.json').read_text())
    proc=subprocess.Popen([shutil.which('ffmpeg'),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1600x650','-r','15','-i','-','-an','-c:v','libx264','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'comparison.mp4')],stdin=subprocess.PIPE)
    for frame in range(0,len(initial['frames']),4):
        im=Image.new('RGB',(1600,650));im.paste(panel(initial,frame,'BEFORE TRAINING: random tie breaking'),(0,0));im.paste(panel(trained,frame,'AFTER 20,000 STEPS: frozen learned policy'),(800,0))
        if frame==480:im.save(ROOT/'preview.png')
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    rows=json.loads((ROOT/'results.json').read_text());summary={}
    for method in ['local_history','no_partner_history']:
        selected=[e for row in rows if row['method']==method for e in row['evaluation']]
        summary[method]={k:float(np.mean([sum(e[k]['jobs']) for e in selected])) for k in ['normal','service_disabled']}
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    video=base64.b64encode((ROOT/'comparison.mp4').read_bytes()).decode()
    (ROOT/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה מקומית בתלת־ממד — תוצאות</title><style>body{{background:#f6f8fb;color:#182334;font:20px/1.8 Arial;max-width:1100px;margin:auto;padding:20px}}video{{width:100%;background:#111}}section{{background:white;padding:22px;margin:18px 0;border-radius:12px}}b{{color:#163c68}}</style><h1>יש עזרה — עדיין אין הוכחה שהלמידה שיפרה אותה</h1><section>שלושה רובוטים קרקעיים מבצעים משלוחים שוב ושוב. כל רובוט מקבל 4 על משלוח שלו ומשלם 0.4 כדי לתחזק מסלול של אחר. אין שירות עצמי. היעדר שירות עצמי הוא אילוץ מלאכותי שמייצר תלות הדדית, ואינו תוצאה של למידה. אין תגמול קבוצתי או בונוס עזרה.</section><video controls playsinline src="data:video/mp4;base64,{video}"></video><section><b>הסרטון:</b> לפני ואחרי אימון, באותו עולם. ההרצה הראשונה שנקבעה מראש, ללא בחירת הצלחה. אחרי האימון: {sum(trained['metrics']['jobs'])} משלוחים, לפניו: {sum(initial['metrics']['jobs'])}. הסרטון הזה אינו מראה שיפור בעקבות למידה. 960 שניות סימולציה בהאצה פי60. המצלמה רואה הכול; המדיניות מקבלת רק חישה מקומית בטווח 5 מטר, חיישן עצמי, מפה קבועה וזיכרון תצפיות ל־120 שניות. אין הודעות בין הרובוטים.</section><section><b>מה נבדק:</b> שתי גרסאות לומד × שלושה זרעי אימון × שלושה עולמות בדיקה. כל אימון נמשך 20,000 צעדי עולם. המדיניות קפואה בבדיקה. עם היסטוריית פעילות מקומית: {summary['local_history']['normal']:.1f} משלוחים בממוצע; כאשר מבטלים פעולות שירות: {summary['local_history']['service_disabled']:.1f}. בלי היסטוריית פעילות שותפים: {summary['no_partner_history']['normal']:.1f}. אלה תשעה ניסויי בדיקה לכל גרסה, אך רק שלושה אימונים עצמאיים.</section><section><b>המסקנה:</b> מדיניות שנלמדה עם תגמול אישי בלבד אכן מבצעת שירות מועיל לאחרים. ביטול השירות פוגע בביצוע המשימה. אבל גם פעולות אקראיות יכולות לעזור בסביבה הזאת, ולכן זה לבדו לא מוכיח שהלמידה יצרה עזרה טובה יותר. התוצאות משתנות בין אימונים, ואין כאן עדיין ראיה יציבה ליתרון של זיכרון שותפים או להדדיות. לא הוכח אלטרואיזם במובן של הקרבת תועלת אישית ארוכת טווח.</section><section><b>מגבלות:</b> זהו ניסוי העברה קטן, לא שחזור Graph-IPD. הועבר רעיון של החלטה מותנית בשותפים ובהיסטוריה; לא הרשתות והמשקלים. תנועת רובוטים קרקעיים רציפה עם בקר קבוע, שירות מופשט, ללא התנגשויות, איומים או דינמיקת טיסה. המבחן הבא, אם ממשיכים, הוא יתרון עקבי מול מדיניות אקראית באותו תקציב פעילות — ולא עוד סרטון מוצלח שנבחר בדיעבד.</section></html>''',encoding='utf8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
