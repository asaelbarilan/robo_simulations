from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/socialjax_author_checkpoints_v1'
data={task:json.loads((OUT/f'{task}.json').read_text()) for task in ['cleanup','harvest_open']}
blocked=json.loads((ROOT/'examples/socialjax_author_no_clean_v1/cleanup.json').read_text())
summary=[]
for task,d in data.items():
    for row in d['rows']:
        summary.append(dict(task=task,seed=row['seed'],policy=row['policy'],team_return=sum(row['returns_by_agent'])))
for row in blocked['rows']:
    summary.append(dict(task='cleanup_no_clean',seed=row['seed'],policy=row['policy'],team_return=sum(row['returns_by_agent'])))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,task in zip(axs,['cleanup','harvest_open']):
    for j,seed in enumerate([17001,17002]):
        vals=[next(r['team_return'] for r in summary if r['task']==task and r['seed']==seed and r['policy']==policy) for policy in ['reference_initial','author_checkpoint']]
        ax.bar(np.arange(2)+(j-.5)*.32,vals,width=.32,label=f'Seed {seed}')
    ax.set_xticks([0,1],['Random initialization','Author checkpoint']);ax.set_title(task)
    ax.set_ylabel('Sum of individual environment rewards');ax.legend(fontsize=8)
fig.suptitle('Frozen inference on two held-out seeds; training provenance not verified')
fig.tight_layout();fig.savefig(OUT/'returns.png',dpi=160);plt.close(fig)
items=''.join(f'<li>{r["task"]}, זרע {r["seed"]}: תגמול צוות מצטבר <b>{r["team_return"]:.0f}</b></li>' for r in summary if r['policy']=='author_checkpoint')
body='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מודלי המחברים — תוצאות והסתייגויות</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f2f5fa;color:#172438;font:18px/1.8 Arial}main{max-width:850px;margin:auto;padding:20px}section{padding:22px;background:white;border:1px solid #ced9e5;border-radius:12px;margin:20px 0}h1{font-size:28px;line-height:1.4}h2{font-size:22px}a{color:#0755a0;overflow-wrap:anywhere}li{margin:10px 0}.notice{background:#fff1c9}img{width:100%;height:auto}@media(max-width:500px){main{padding:12px}section{padding:16px}body{font-size:17px}}</style><main><h1>מצאנו מודלים פעילים של המחברים</h1><p>6 בדצמבר 2026 · בדיקת התנהגות במודלים מוכנים, לא שחזור אימון</p>
<section><h2>הממצא</h2><p>בגרסת השחזור של SocialJax נמצאו שני קובצי מודל המסומנים בתגמול אישי. הטענו אותם ובדקנו את כל שבעת הסוכנים בשתי אפיזודות חדשות של 1,000 צעדים לכל משימה. המודל של Clean Up מנקה ואוסף משאבים, בניגוד לאתחול אקראי ולאימון הקצר שלנו.</p><p>שתי המשימות ושני הזרעים נקבעו לפני צפייה בתוצאות. לא בחרנו מודל לפי תגמול קבוצתי.</p></section>
<section><h2>המספרים</h2><img src="returns.png" alt="תגמול מצטבר לכל צוות בשני זרעים מול אתחול אקראי"><ul>ITEMS</ul><p>התגמולים הם יחידות הסביבה, ובענף האישי הם כוללים הכפלה במספר הסוכנים. אלה שתי אפיזודות לכל תנאי, לא אומדן אמין לביצועים כלליים.</p></section>
<section><h2>האם הניקוי תורם למשימה?</h2><p>הפעלנו את אותו מודל באותם זרעים, אך החלפנו כל פעולת ניקוי ב״הישאר במקום״. הקוד שומר גם את הפעולה שהתבקשה וגם את הפעולה שבוצעה. השוואה זו בוחנת את התלות בניקוי; היא אינה מראה שהניקוי הוא הקרבה אישית או העדפה אלטרואיסטית.</p><p><a href="../socialjax_author_no_clean_v1/cleanup.json">תוצאות התערבות הניקוי</a> · <a href="../socialjax_author_no_clean_v1/cleanup_eval_protocol.json">פרוטוקול ההתערבות</a></p></section>
<section class="notice"><h2>מה עדיין לא הוכח?</h2><ul><li>אלה קובצי המחברים במאגר, אך שם הקובץ אינו יומן אימון. לא אומתו תקציב האימון, התגמולים בזמן האימון או התאמה לעקומה מסוימת במאמר.</li><li>המודלים שפורסמו מכילים רשת אחת המופעלת על כל הסוכנים. אין כאן הוכחה להיווצרות עזרה אצל שבעה לומדים נפרדים.</li><li>ניקוי יכול להועיל גם למנקה עצמו. יש למדוד עלות אישית ותועלת לאחרים לפני שמשתמשים במונח אלטרואיזם.</li><li>גרסת השחזור כוללת באג חפיפה שהמחברים תיקנו מאוחר יותר. התוצאה דורשת בדיקה גם בגרסה המתוקנת.</li></ul></section>
<section><h2>מה מצב האימון שלנו?</h2><p>אימנו את הקוד המקורי בתגמול אישי ועם רשתות נפרדות במשך 4,000 צעדים בכל אחת משתי המשימות. הושלמו ארבע אפיזודות סביבה בכל אימון ו־160 עדכוני אופטימיזציה לכל רשת. בהערכה נפרדת של Clean Up, כל שבעת הסוכנים קיבלו אפס תגמול בשני הזרעים, לפני האימון וגם אחריו. אין להסיק מכך שאימון בתקציב המאמר ייכשל.</p><p><a href="../socialjax_frozen_eval_v1/cleanup.json">הערכה לכל סוכן — Clean Up</a> · <a href="../socialjax_frozen_eval_v1/harvest_open.json">Harvest</a></p></section>
<section><h2>החלק הבא במחקר</h2><p>ראשית נברר את מקור המודלים ואת תנאי האימון. לאחר מכן נבחן האם סוכן שמנקה משלם מחיר אישי, כיצד שאר הסוכנים מרוויחים, והאם ההתנהגות נשמרת עם שותפים חדשים. זה כיוון לבדיקה, לא שאלת תזה שנבחרה ולא תוצאה שמוכיחה את ה־goal.</p><p>לטובת אימון מקומי הוקמה סביבת Linux ו־JAX זיהה את ה־GPU. תצורת המאמר כוללת 300 מיליון צעדים ו־256 סביבות; מערך התצפיות שלה לבדו נאמד בכ־15.35GiB, לפני שאר זיכרון האימון, לעומת כ־8GiB ב־GPU המקומי. שינוי גודל האצווה יתועד כהתאמה, ולא כשחזור זהה.</p></section>
<section><h2>מקורות וקבצים</h2><p><a href="inventory.json">מקור הקבצים וחתימות</a> · <a href="cleanup.json">תוצאות Clean Up לכל סוכן</a> · <a href="harvest_open.json">תוצאות Harvest לכל סוכן</a> · <a href="../socialjax_official_smoke_v1/index.html">דוח התקנת הקוד והבדיקות</a> · <a href="https://arxiv.org/html/2503.14576v3">המאמר</a> · <a href="https://github.com/cooperativex/SocialJax/tree/socialjax_v1.1.0/checkpoints">קובצי המחברים</a></p></section></main></html>'''
provenance_notice='''<section class="notice"><h2>עדכון ביקורת מקור: המודלים אינם ראיה לתגמול אישי בלבד</h2><p>שני קובצי המודל עודכנו ב־commit בשם <a href="https://github.com/cooperativex/SocialJax/commit/7102d0320a317e2a19df0cfe187e750c1ee155cc">fix transfer</a>. חתימות קובצי Git תואמות בדיוק לקבצים שהרצנו. קוד TRANSFER שומר לאותם שמות, למרות הסיומת individual; בתצורה שלו מופעלת העברת תגמולים.</p><p>בתצורה שנבדקה, סוכן מקבל רבע מהתגמול האישי ועוד שמינית מסכום תגמולי האחרים. גם קוד SVO משתמש באותו שם פלט. אין יומן אימון שמוכיח איזה מסלול יצר את המשקולות. לכן שני המודלים מוצאים ממאגר הראיות ללמידת עזרה מתגמול אישי בלבד. התוצאות שלהלן נשמרות כהדגמה של התנהגות מועילה, לא כהוכחת הופעה עצמאית.</p><p>ששת ניסויי האימון שלנו נבדקו בנפרד: מנגנוני SVO, העברת תגמולים, תגמול משותף וסלידה מאי־שוויון כבויים בתצורות שהורצו. נוספה בדיקת מנגנונים בפועל לפני אימון, במקום להסתמך על השם individual.</p><p><a href="provenance_audit.json">ראיות מהיסטוריית המקור</a> · <a href="reward_gate_audit.json">בדיקת מנגנוני התגמול</a></p></section>'''
body=body.replace('<section><h2>הממצא</h2>',provenance_notice+'<section><h2>הממצא ההתנהגותי — ללא טענה על מקור הלמידה</h2>')
(OUT/'index.html').write_text(body.replace('ITEMS',items).replace('השוואה זו בוחנת', 'ביטול הניקוי הוריד את תגמול הצוות מ־4,004 ו־4,802 לאפס בשני הזרעים. השוואה זו בוחנת'),encoding='utf-8')
print(json.dumps(summary))
