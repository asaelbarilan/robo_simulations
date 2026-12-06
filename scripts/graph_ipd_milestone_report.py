"""Freeze a prespecified training prefix; never select a high-performing point."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser()
parser.add_argument('--round',type=int,choices=[5000,20000,50000,100000,200000],default=5000)
ROUND=parser.parse_args().round
ROOT=Path(__file__).resolve().parents[1]/'examples';OUT=ROOT/f'graph_ipd_milestone{ROUND}_v1'
OUT.mkdir(exist_ok=True)
rows={};summaries={};fig,ax=plt.subplots(figsize=(7,4.5))
for name,label in [('original','Original code'),('corrected','Both corrections')]:
    src=ROOT/f'graph_ipd_long_{name}_v1';checkpoint=src/f'policy_rep0_round{ROUND}.pt'
    assert checkpoint.exists(),'Prespecified milestone checkpoint not ready'
    data=[]
    for line in (src/'progress_history.jsonl').read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):continue
        v=json.loads(line)
        if v['repetition']==0 and v['completed_rounds']<=ROUND:data.append(v)
    assert [v['completed_rounds'] for v in data]==list(range(100,ROUND+1,100))
    prev=[0,0]
    for v in data:
        assert sum(v['action_counts'])==64*v['completed_rounds']
        delta=[v['action_counts'][i]-prev[i] for i in range(2)];prev=v['action_counts']
        assert sum(delta)==6400 and delta[1]/sum(delta)==v['cooperation_last_block']
    summaries[name]=dict(first1000_mean_cooperation=float(np.mean([v['cooperation_last_block'] for v in data[:10]])),last1000_mean_cooperation=float(np.mean([v['cooperation_last_block'] for v in data[-10:]])),last100_cooperation=data[-1]['cooperation_last_block'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    rows[name]=data
    ax.plot([v['completed_rounds'] for v in data],[v['cooperation_last_block'] for v in data],label=label)
ax.axvline(1000,color='gray',ls=':',label='Earlier pilot ended here')
ax.set(xlabel='Training round',ylabel='Cooperative actions per 100-round block',ylim=(0,1),title=f'Prespecified milestone: {ROUND:,} rounds, training seed 0')
ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'training_prefix.png',dpi=160)
result=dict(status=f'Prespecified {ROUND}-round milestone reached; long study ongoing',summaries=summaries,training_prefix=rows,limitations=['One training seed, not independent blocks','Training behavior, not frozen-policy robustness',f'No outcome-based checkpoint selection; {ROUND} was prespecified','No claim of intrinsic altruistic preference'])
(OUT/'result.json').write_text(json.dumps(result,indent=2))
items=''.join(f'<li><b>{"המקור" if name=="original" else "שני התיקונים"}:</b> ממוצע הפעולות המשתפות ב־1,000 הסבבים הראשונים {v["first1000_mean_cooperation"]:.1%}; ב־1,000 הסבבים האחרונים לפני נקודת השמירה {v["last1000_mean_cooperation"]:.1%}.</li>' for name,v in summaries.items())
(OUT/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>נקודת 5,000 הסבבים</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:850px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}.note{{background:#fff0c2}}</style><main><h1>מה השתנה אחרי הפיילוט הקצר?</h1><section class="note"><b>תוצאת ביניים מזרע אימון אחד. האימון הארוך נמשך.</b><p>נקודת 5,000 הסבבים נקבעה לפני תחילת האימון. היא לא נבחרה בגלל התוצאה. כל התגמולים נשארו אישיים, ללא משקל חברתי.</p></section><section><h2>עקומת הלמידה עד נקודת השמירה</h2><ul>{items}</ul><img src="training_prefix.png" alt="עקומת שיתוף הפעולה מההתחלה עד 5000 סבבים"><p><a href="training_prefix.png">הגרף בגודל מלא</a></p><p>כל נקודה מייצגת מאה סבבים מאותה ריצת אימון. הנקודות אינן זרעי אימון עצמאיים, ואין לפרש אותן כחזרות סטטיסטיות.</p></section><section><h2>מה זה אומר?</h2><p>את המסקנה מהפיילוט של 1,000 סבבים צריך להגביל לאותו תקציב קצר. התנהגות בזמן אימון יכולה להשתנות בהמשך. עדיין צריך לבדוק האם התוצאה נשמרת לאורך זמן, בזרעים נוספים ובהערכה ללא עדכוני משקלים.</p><p>פעולה משתפת כאן עולה לסוכן 0.1 ומועילה לשותף ב־0.5 ברגע הפעולה. הופעתה מתוך תגמול אישי יכולה לשקף הדדיות משתלמת. היא אינה לבדה הוכחה להעדפה אלטרואיסטית פנימית.</p></section><section><h2>הבדיקה הבאה שנקבעה</h2><p>להעריך את המודלים השמורים מסבב 5,000 בשמונה זרעי סביבה חדשים: עם בחירת השותפים שנלמדה, ומול בחירה אקראית. לא יבוצעו עדכוני משקלים בזמן ההערכה. החלפה בין אוכלוסיות מזרעי אימון שונים תיבדק כאשר יהיו מודלים כאלה.</p><p>זה עדיין משחק מופשט עם גישה להיסטוריית מועמדים, לא ניסוי ברחפנים ללא תקשורת. המחקר נשאר פתוח.</p><p><a href="result.json">נתוני העקומה וטביעות אצבע של המודלים</a> · <a href="../graph_ipd_long_study_v1/index.html">הפרוטוקול שנקבע מראש</a> · <a href="../graph_ipd_eval_plumbing_validation_v1/index.html">בדיקות כלי ההערכה</a></p></section></main></html>''',encoding='utf-8')
if ROUND!=5000:
    page=OUT/'index.html'
    page.write_text(page.read_text(encoding='utf-8').replace('5,000',f'{ROUND:,}').replace('5000',str(ROUND)),encoding='utf-8')
print(json.dumps(summaries))
