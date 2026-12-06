import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/partner_response_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==60
    summaries=[];table='';seed_table='';fig,ax=plt.subplots(figsize=(8,4))
    for horizon in (100,1000,10000):
        for learning in (False,True):
            v=[r['effects'][str(int(learning))][str(horizon)] for r in rows]
            summary=dict(horizon=horizon,partners_learn=learning,
                         own=float(np.mean([x['own'] for x in v])),others=float(np.mean([x['others'] for x in v])),
                         discounted_own=float(np.mean([x['discounted_own'] for x in v])),
                         others_clean=float(np.mean([x['others_clean'] for x in v])),
                         costly_help=sum(x['own']< -1e-6 and x['others']>1e-6 for x in v),cases=60)
            summaries.append(summary)
            table+=f"<tr><td>{horizon}</td><td>{'לומדים' if learning else 'קפואים'}</td><td>{summary['own']:.2f}</td><td>{summary['others']:.2f}</td><td>{summary['discounted_own']:.2f}</td><td>{summary['others_clean']:.2f}</td><td>{summary['costly_help']}/60</td></tr>"
    seed_did=[]
    for source in range(1101,1106):
        selected=[r for r in rows if r['source']==source]
        differences=[]
        for horizon in (100,1000,10000):
            d=float(np.mean([r['effects']['1'][str(horizon)]['others_clean']-r['effects']['0'][str(horizon)]['others_clean'] for r in selected]))
            differences.append(d);seed_did.append(dict(source=source,horizon=horizon,others_clean_difference_in_differences=d))
        ax.plot([100,1000,10000],differences,marker='o',label=str(source))
        seed_table+=f'<tr><td>{source}</td>'+''.join(f'<td>{x:.2f}</td>' for x in differences)+'</tr>'
    ax.set_xscale('log');ax.axhline(0,color='gray',lw=1);ax.set(xlabel='Follow-up seconds',ylabel='Partner cleaning: learning-on effect minus frozen effect',title='Effect of one initial CLEAN versus WORK; five source teams');ax.legend(title='Source seed')
    fig.tight_layout();fig.savefig(ROOT/'response.png',dpi=160);plt.close(fig)
    (ROOT/'aggregate.json').write_text(json.dumps(dict(summary=summaries,seed_difference_in_differences=seed_did),indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>האם עזרה משנה את למידת השותפים?</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:850px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>פעולת עזרה אחת: מצב התשתית או שינוי בלמידת השותפים?</h1><p>בדיקה סיבתית בסימולטור, 6 בדצמבר 2026. ה-goal פעיל. אין תגמול חברתי, מנגנון תודה או תגובת החזרת טובה מתוכנתת.</p>
<p><strong>התוצאה:</strong> ב־100 וב־1,000 צעדים לא היה הבדל בין עדכון שותפים להקפאתם בהשפעת ההתערבות על הכנסות ותחזוקת האחרים, בכל 60 המקרים. ב־10,000 צעדים הופיע הבדל ב־5 מקרים בלבד, בלי כיוון אחיד בין קבוצות. לא נמצאה כאן עדות לתגובת החזרת טובה עקבית שנובעת מעדכון השותפים.</p>
<p>התחזוקה הכפויה בתחילת הריצה גם לא שיפרה בממוצע את ההכנסה הכוללת. זו בדיקת השפעה של פעולה, ולא בחירה של רגע שבו המדיניות עצמה החליטה לעזור. אין להסיק ממנה שכל תחזוקה מזיקה או שאין הדדיות אפשרית במצבים אחרים.</p>
<h2>ארבע ריצות מאותו מצב</h2><p>בכל מקרה השווינו תחזוקה מול עבודה בהחלטה הראשונה של רובוט אחד. חזרנו על ההשוואה כאשר חמשת השותפים ממשיכים לעדכן את טבלאות הלמידה שלהם, וכאשר הטבלאות קפואות. הרובוט שבו מתערבים נשאר עם טבלה קפואה בשני התנאים. כולם חוקרים פעולות בהסתברות 5%, עם אותם זרעים. כך נבדק ההבדל שיוצרים עדכוני השותפים, מעבר להבדל במצב הפיזי.</p>
<p>חמש קבוצות מקור שנלמדו עם זיכרון מקומי, כל ששת התפקידים ושני עולמות חדשים: 60 מקרים, ארבע זרועות לכל מקרה, 240 ריצות. כל ריצה נמשכת 10,000 שניות. בעולמות האלה העומס ההתחלתי הוא 3 או 1; המסקנה אינה מכסה כל מצב אפשרי. האימון/המשך הלמידה משתמשים בתגמול האישי בלבד. ההתערבות בודקת פעולה אחת ואינה כלל החלטה שנוסף למדיניות.</p>
<h2>מה השתנה בעקבות תחזוקה במקום עבודה?</h2><p>הטבלה מציגה הבדל ממוצע בין שתי זרועות הפעולה, לא את התועלת הכוללת. הפרש חיובי בתחזוקת האחרים אינו בהכרח טובה שהוחזרה; התחזוקה עשויה לאפשר יותר משלוחים וכך ליצור צורך חדש בתחזוקה. ההכנסה המהוונת משתמשת ב־0.99 לשנייה, כמו מטרת הלמידה.</p>
<div class="scroll"><table><tr><th>אופק</th><th>שותפים</th><th>הכנסת המבצע</th><th>הכנסת האחרים</th><th>הכנסה אישית מהוונת</th><th>תחזוקת האחרים</th><th>הפסד למבצע ורווח לאחרים</th></tr>TABLE</table></div>
<h2>התרומה של המשך הלמידה</h2><p>כאן מפחיתים מהשפעת העזרה עם שותפים לומדים את השפעתה עם שותפים קפואים. זהו הפרש־בין־הפרשים בתוך הסימולטור. כל קו הוא ממוצע של 12 מקרים מאותה קבוצת מקור; המקרים בתוך קבוצה אינם חזרות אימון עצמאיות.</p>
<img src="response.png" alt="הבדל בהשפעת פעולת התחזוקה כאשר השותפים ממשיכים ללמוד"><div class="scroll"><table><tr><th>זרע מקור</th><th>100 שניות</th><th>1,000 שניות</th><th>10,000 שניות</th></tr>SEEDS</table></div>
<h2>מה הבדיקה אינה מוכיחה</h2><p>השוואת הזרועות מאמודת את ההשפעה של פעולה התחלתית בתנאים שהוגדרו. היא אינה מראה שהרובוט למד לחזות את ההשפעה הזו או משתמש בה לבחירת פעולה. אין כאן מימוש של LOQA/POLA, ואין ראיה שהשותפים זיהו מי עזר או פיתחו כוונה להחזיר טובה. עדיין אפשר לראות שינוי בגלל מסלול למידה רגיש למצב ולביקורים בטבלה.</p>
<p>התחזוקה משפיעה על תשתית משותפת לכל הקבוצה. השותפים אינם יכולים להעניק או לשלול את התועלת רק מהרובוט שעזר. זו מגבלה של מבנה המשחק, בנוסף למגבלת המידע על זהות העוזר. אין להסיק מהתוצאה שמידול שותפים לא יכול לעזור במשחק אחר.</p>
<p><a href="protocol.json">פרוטוקול</a> · <a href="summary.json">כל ההבדלים</a> · <a href="aggregate.json">סיכום לפי קבוצת מקור</a> · <a href="../private_reward_index.html">כל רצף המחקר</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table).replace('SEEDS',seed_table).replace('מאמודת','אומדת'),encoding='utf8')
    print(json.dumps(summaries))


if __name__=='__main__':main()
