from pathlib import Path
import csv,gzip,json,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
NAMES=['graph_ipd_original_loop_smoke_v1','graph_ipd_original_loop_paper_pilot_v1']
fig,ax=plt.subplots(figsize=(8,4));summaries=[]
for name in NAMES:
    out=ROOT/'examples'/name
    result=json.loads((out/'result.json').read_text());cfg=json.loads((out/'effective_config.json').read_text())
    rows=list(csv.DictReader(gzip.open(out/'summary_agent_raw.gz','rt')))
    for row in rows:
        expected=sum(float(row[k])*v for k,v in [('(D,D)',-.2),('(D,C)',.3),('(C,D)',-.3),('(C,C)',.2)])
        assert np.isclose(expected,float(row['sum_reward']))
    for rep in range(cfg['repeat_experiment']):
        subset=[r for r in rows if int(r['iteration'])==rep]
        steps=sorted(set(int(r['step']) for r in subset));series=[]
        for step in steps:
            block=[r for r in subset if int(r['step'])==step]
            total=sum(float(r[k]) for r in block for k in ['(D,D)','(D,C)','(C,D)','(C,C)'])
            coop=sum(float(r[k]) for r in block for k in ['(C,D)','(C,C)'])
            series.append(dict(round=step+1,cooperation=coop/total,own_reward_sum=sum(float(r['sum_reward']) for r in block),experiences=total))
        assert sum(x['experiences'] for x in series)==cfg['num_steps']*sum(cfg['population'].values())*2
        summaries.append(dict(run=name,repetition=rep,series=series))
        ax.plot([x['round'] for x in series],[x['cooperation'] for x in series],label=f"N={sum(cfg['population'].values())}, seed-index {rep}")
ax.set(xlabel='Training round (block end)',ylabel='Cooperative action fraction',ylim=(0,1),title='Original loop; short runs, no learning-effect control yet')
ax.legend();ax.grid(alpha=.2);fig.tight_layout()
out=ROOT/'examples/graph_ipd_original_loop_paper_pilot_v1';fig.savefig(out/'cooperation.png',dpi=160)
(out/'metrics_audit.json').write_text(json.dumps(dict(status='Private payoff totals verified against every recorded action-count row',runs=summaries),indent=2))
html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שחזור משחק חוזר — התקדמות</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}main{max-width:850px;margin:auto;padding:18px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}img{width:100%}a{color:#0755a0;overflow-wrap:anywhere}.note{background:#fff0c2}</style><main><h1>לולאת המשחק ובחירת השותפים פועלת</h1><section class="note"><b>שחזור חלקי של הקוד — לא שחזור תוצאות המאמר.</b><p>נשמרו פונקציות הלמידה, התגמולים וסדר הפעולות המקוריים, כולל בעיות הקוד שכבר זוהו. קריאות Ray הוחלפו בקריאות סינכרוניות, עם העתקת הנתונים ומצב אקראיות נפרד לכל סוכן. שקילות מלאה להרצה מבוזרת עדיין לא הוכחה.</p></section><section><h2>מה הורץ?</h2><ul><li>תצורת הבדיקה הקצרה של המאגר: ארבעה שחקנים וארבעה בוררים לומדים, 200 סבבים, שתי חזרות.</li><li>תצורת המאמר עם היסטוריה באורך חמש וללא מזהה שותף: 32 שחקנים ו־32 בוררים לומדים, 1,000 סבבים, חזרה אחת.</li></ul><p>בכל רשת השתנו פרמטרים. סכומי התגמול האישי אומתו כנגד ספירות הפעולות בכל שורת התוצאות. לא נוסף תגמול חברתי ולא הוכנסה אסטרטגיית הדדיות מתוכנתת.</p><p>המאמר משתמש ב־200,000 סבבים וב־20 זרעים בתנאי בחירת השותפים. ריצת 32 הסוכנים כאן היא רק 0.5% מאורך האימון ובזרע אחד.</p></section><section><h2>מה רואים — ומה עדיין אי אפשר להסיק?</h2><img src="cooperation.png" alt="שיעור פעולות משתפות לאורך הריצות הקצרות"><p><b>בריצת 32 הסוכנים:</b> שיעור הפעולות המשתפות היה כ־47% במאה הסבבים הראשונים וכ־29% במאה האחרונים. זו ירידה בריצה קצרה אחת, ולא מסקנה על ביצועי השיטה באימון מלא.</p><p><a href="cooperation.png">פתיחת הגרף בגודל מלא</a></p><p>הגרף מתאר פעולות במהלך האימון. הוא אינו מוכיח שהלמידה יצרה שיתוף פעולה: דרושות השוואות לאתחול מוקפא, לבחירת שותפים אקראית ולמספר זרעים. בפרט, התנהגות משתפת כבר בתחילת הריצה עשויה לנבוע מהאתחול.</p><p>העובדה שמשקלי הרשת השתנו מוכיחה שבוצעו עדכונים, ולא שהושגה מדיניות טובה או העדפה אלטרואיסטית. גם שיתוף פעולה מוצלח מתוך תגמול אישי עשוי להיות הדדיות המשתלמת לאורך זמן.</p></section><section><h2>המשך</h2><p>לאמת שחזור דטרמיניסטי של המתאם, להריץ בקרות ולהגדיל את האימון. להשוות בנפרד את המקור לתיקוני שיוך התגמולים וממדי השגיאה. לאחר שחזור תופעה יציבה, לבחון אילו דרישות מידע וזיכרון אפשר להעביר למשימה רובוטית ללא מסרים.</p><p><a href="metrics_audit.json">מדדים ואימות התגמולים</a> · <a href="result.json">אימות עדכוני הרשתות</a> · <a href="provenance.json">מקור והתאמות</a> · <a href="effective_config.json">תצורה מלאה</a> · <a href="../graph_ipd_direct_method_audit_v1/index.html">בדיקת בעיות הקוד</a></p></section></main></html>'''
(out/'index.html').write_text(html,encoding='utf-8')
print(json.dumps([dict(run=x['run'],rep=x['repetition'],first=x['series'][0]['cooperation'],last=x['series'][-1]['cooperation']) for x in summaries]))
