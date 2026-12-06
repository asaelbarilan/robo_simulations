"""Matched single-seed 2x2 correction comparison; not paper outcome replication."""
from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]/'examples'
OUT=ROOT/'graph_ipd_corrections_comparison_v1';OUT.mkdir(exist_ok=True)
CASES=[('original','Original','graph_ipd_original_loop_paper_pilot_replay_v1'),('loss','Loss shape only','graph_ipd_correction_loss_v1'),('order','Reward order only','graph_ipd_correction_order_v1'),('both','Both corrections','graph_ipd_correction_both_v1'),('frozen','Frozen','graph_ipd_original_loop_paper_pilot_frozen_v1')]
HE={'original':'הקוד המקורי','loss':'תיקון ממדי השגיאה בלבד','order':'תיקון סדר התגמולים בלבד','both':'שני התיקונים יחד','frozen':'ללא למידה'}
def read(p):return json.loads(p.read_text())
base=read(ROOT/CASES[0][2]/'result.json');cfg=read(ROOT/CASES[0][2]/'effective_config.json')
fig,axs=plt.subplots(2,1,figsize=(8,8),sharex=True);results={}
for key,label,name in CASES:
    path=ROOT/name;r=read(path/'result.json')
    assert read(path/'effective_config.json')==cfg
    assert len(r['actors'])==len(base['actors'])==64
    for a,b in zip(r['actors'],base['actors']):
        assert a['initial_parameters_sha256']==b['initial_parameters_sha256']
        for kind in a['trace']:assert a['trace'][kind][0]==b['trace'][kind][0]
    if key in ('loss','both'):
        assert all(a['aligned_shape_checks']==999 for a in r['actors'] if a['name']=='dqn')
    if key in ('loss','order','both'):
        patch=read(path/'corrections.json');assert patch['fix_loss']==(key in ('loss','both'));assert patch['fix_order']==(key in ('order','both'))
    rows=list(csv.DictReader(gzip.open(path/'summary_agent_raw.gz','rt')))
    for row in rows:
        expected=sum(float(row[k])*w for k,w in [('(D,D)',-.2),('(D,C)',.3),('(C,D)',-.3),('(C,C)',.2)])
        assert np.isclose(expected,float(row['sum_reward']))
    points=[]
    for step in sorted(set(int(row['step']) for row in rows)):
        block=[row for row in rows if int(row['step'])==step]
        total=sum(float(row[k]) for row in block for k in ['(D,D)','(D,C)','(C,D)','(C,C)']);assert total==6400
        points.append(dict(round=step+1,cooperation=sum(float(row[k]) for row in block for k in ['(C,D)','(C,C)'])/total,payoff_per_action=sum(float(row['sum_reward']) for row in block)/total))
    results[key]=dict(source=name,points=points,aligned_shape_checks=sum(a.get('aligned_shape_checks',0) for a in r['actors']))
    axs[0].plot([v['round'] for v in points],[v['cooperation'] for v in points],label=label)
    axs[1].plot([v['round'] for v in points],[v['payoff_per_action'] for v in points],label=label)
axs[0].set(title='Matched initialization: N=32, one seed, 1,000 rounds',ylabel='Cooperative action fraction',ylim=(0,1));axs[0].legend(fontsize=9)
axs[1].set(xlabel='Round (100-round block end)',ylabel='Personal payoff per action')
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160)
last={k:v['points'][-1] for k,v in results.items()}
order_run=read(ROOT/'graph_ipd_correction_order_v1/result.json')
order_traces_identical=all(a['trace']==b['trace'] for a,b in zip(order_run['actors'],base['actors']))
assert order_traces_identical
interaction=last['both']['cooperation']-last['loss']['cooperation']-last['order']['cooperation']+last['original']['cooperation']
(OUT/'result.json').write_text(json.dumps(dict(checks='All initial hashes, first decisions, configurations and payoff rows verified; 999 aligned DQN updates per player in loss-corrected cases',conditions=results,order_only_traces_identical_to_original=order_traces_identical,last_block_cooperation_interaction=interaction,limitation='Single-seed descriptive 2x2 comparison, not significance or generalization; source next-state semantics and SAC remain unchanged'),indent=2))
items=''.join(f'<li><b>{HE[k]}:</b> {v["cooperation"]:.1%} פעולות משתפות; תשלום אישי ממוצע לפעולה <bdi dir="ltr">{v["payoff_per_action"]:.4f}</bdi>.</li>' for k,v in last.items())
html=f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>השפעת תיקוני קוד</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:850px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}li{{margin:12px 0}}.note{{background:#fff0c2}}</style><main><h1>האם תיקוני הקוד משנים את התוצאה?</h1><section class="note"><b>32 שחקנים ו־32 בוררים לומדים, אותו אתחול, 1,000 סבבים, זרע אחד.</b><p>ארבעה תנאי למידה: המקור, תיקון ממדי שגיאת DQN, תיקון סדר שיוך התגמולים, ושני התיקונים יחד. נוסף גם תנאי ללא למידה. בכל התנאים התגמול אישי בלבד.</p></section><section><h2>המאה האחרונה של הסבבים</h2><ul>{items}</ul><img src="comparison.png" alt="השוואת ארבעת תנאי הלמידה ובקרת רשתות קפואות"><p><a href="comparison.png">פתיחת הגרף בגודל מלא</a></p></section><section><h2>מה בדיוק תוקן?</h2><p>בתיקון השגיאה, כל ערך Q מושווה ליעד של המעבר שלו, במקום הרחבה למטריצת השוואות בין מעברים. התאמת הממדים אומתה בכל אחד מ־31,968 עדכוני DQN בכל תנאי הכולל תיקון זה.</p><p>בתיקון הסדר, התגמולים נוספים למאגר באותו סדר שבו נבחרו הפעולות. התאמת המצבים, הפעולות והתגמולים אומתה ישירות לכל 32 הסוכנים ב־12 הסבבים הראשונים בכל תנאי הכולל תיקון זה.</p><p>המקור נשמר ללא שינוי. התיקונים נטענים בזיכרון ונשמרים כקובצי diff מפורשים. לא שונו תשלומי המשחק, המידע הזמין, עדכוני SAC או הגדרת המצב הבא.</p></section><section><h2>מה אפשר להסיק?</h2><p>התשלום הממוצע לפעולה בכלל האוכלוסייה שווה במשחק הזה <bdi dir="ltr">−0.2 + 0.4 × p(C)</bdi>. שני צירי הגרף קשורים אלגברית ואינם ראיות בלתי־תלויות להצלחה.</p><p><b>בפיילוט הזה, תיקון שתי הבעיות לא העלה את שיתוף הפעולה.</b> שני התיקונים יחד הניבו כ־26% פעולות משתפות במקטע האחרון, לעומת כ־29% במקור. זו השוואה בתוך זרע אחד בלבד.</p><p>בתיקון הסדר בלבד, כל רצפי הפעולות ובחירת השותפים זהים למקור. זה תואם להסבר אלגברי: בחישוב השגיאה המקורי, הגרדיאנט תלוי בממוצע היעדים, ולכן ערבוב התגמולים אינו משנה אותו בחשבון מדויק. לאחר תיקון ממדי השגיאה, הסדר כן משפיע. <a href="gradient_order_witness.json">בדיקה מספרית והנגזרת</a>.</p><p>זו בדיקה מבוקרת של השפעת שני שינויים בקוד בריצה אחת, ולא בדיקה של טענה כללית על אלטרואיזם. אין מבחן מובהקות ואין כאן אומדן אמינות על פני זרעים.</p><p>שיתוף פעולה שמופיע יכול להיות הדדיות המשתלמת לאורך זמן; היעדרו בפיילוט קצר אינו מוכיח שאי אפשר ללמוד עזרה. כדי לפרש את השיטה דרושים אימון ממושך, זרעים נוספים, ובידוד תרומת בחירת השותפים.</p><p>השלב הבא ייקבע מתוך המדדים האלה, תוך שמירת מסלול המקור ומסלול התיקונים נפרדים. ה־goal המחקרי נשאר פתוח.</p><p><a href="result.json">נתונים ואימותים</a> · <a href="../graph_ipd_correction_both_v1/corrections.json">תיעוד התיקונים</a> · <a href="../graph_ipd_correction_both_v1/dqn_step_train.patch">תיקון השגיאה</a> · <a href="../graph_ipd_correction_both_v1/process_train.patch">תיקון הסדר</a></p></section></main></html>'''
(OUT/'index.html').write_text(html,encoding='utf-8');print(json.dumps(last))
