import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/partner_information_v1')


def main():
    rows=json.loads((ROOT/'prediction_results.json').read_text());table=''
    names={'prevalence':'שיעור אירועים כללי','local':'תצפית אישית ופעולה','history':'גם זיכרון מקומי','privileged_phase_counts':'גם מצבי השותפים — מידע נוסף'}
    fig,ax=plt.subplots(figsize=(8,4))
    for i,(model,label) in enumerate(names.items()):
        v=[r for r in rows if r['model']==model]
        ax.scatter([i]*5,[r['brier'] for r in v])
        table+=f"<tr><td>{label}</td><td>{np.mean([r['brier'] for r in v]):.4f}</td><td>{np.mean([r['auc'] for r in v]):.3f}</td></tr>"
    ax.set_xticks(range(4),['Base rate','Local','Local + history','Privileged phases']);ax.set_ylabel('Brier error (lower is better)')
    ax.set_title('Held-out learned team and unseen worlds; each dot is one team')
    fig.tight_layout();fig.savefig(ROOT/'prediction.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מה אפשר לדעת על השותפים?</title><style>body{font:19px/1.8 Arial;max-width:950px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:600px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>חיזוי פעילות אינו זיהוי של מי שעזר</h1><p>6 בדצמבר 2026. בדיקת מידע לקראת מודל שותפים. ה-goal עדיין פעיל. לא שינינו את התגמול ולא אימנו כאן מדיניות חדשה של רובוטים.</p>
<h2>שני עוזרים שונים, אותה תצפית בדיוק</h2><p>בנינו שתי ריצות סימטריות: פעם רובוט 1 מתחזק ופעם רובוט 2. רובוט 0 מפעיל אותה מדיניות שנלמדה. במשך 600 צעדים התצפיות, הפעולות, ההכנסות והזיכרון המקומי של רובוט 0 זהים בדיוק, גם אם מוסיפים את נורית פעילות התחזוקה. זהות הרובוט שנמצא במצב תחזוקה שונה ב־401 מהצעדים.</p>
<p>זו דוגמה נגדית לזיהוי ודאי של העוזר מהמידע הקיים, לא הוכחה ששיתוף פעולה אינו אפשרי ללא זיהוי. השותפים בדוגמה כתובים מראש לצורך בדיקת המידע בלבד; הדוגמה אינה ראיה להופעה עצמאית של עזרה ואינה משמשת לאימון.</p>
<h2>האם בכל זאת אפשר לחזות פעילות?</h2><p>אספנו התנהגות של חמש קבוצות שכבר למדו עם זיכרון מקומי. בכל החלטה שאלנו: האם רובוט אחר יתחיל תחזוקה בחמש השניות הבאות? ההחלטות הסימולטניות ברגע הנוכחי אינן חלק מהיעד. אימנו חוזה לוגיסטי בשלוש רמות מידע והשווינו לתדירות האירועים בלבד. בכל בדיקה קבוצת מקור שלמה ועולמות ההערכה שלה הוצאו מהאימון.</p>
<img src="prediction.png" alt="שגיאת חיזוי לפי המידע הזמין"><div class="scroll"><table><tr><th>מידע</th><th>שגיאת Brier — נמוך יותר עדיף</th><th>AUC — גבוה יותר עדיף</th></tr>TABLE</table></div>
<p>הזיכרון המקומי שיפר מעט את החיזוי בחמש הקבוצות שהוצאו מהאימון. גישה למצבי השותפים שיפרה אותו יותר. האפשרות האחרונה היא בקרת מידע מועדפת: מידע זה אינו ניתן לרובוטים בניסויי הלמידה הקודמים. מימושו באמצעות ראייה ידרוש מודל חיישן, טווח והסתרות; אין כאן הדגמת ראייה ללא תקשורת.</p>
<h2>מה עוד חסר למודל של תגובות?</h2><p>החוזה מנבא התנהגות של מדיניות קפואה. הוא אינו יודע איך השותפים יעדכנו את המדיניות לאחר עזרה או ניצול, ואינו אומד השפעה סיבתית של פעולה אחרת. תוויות האירועים לקוחות מהסימולטור לצורך בדיקה אופליין בלבד; הן אינן תגמול חברתי ואינן מועברות ללומדי ה-RL. אף רובוט לא בחר פעולה באמצעות החוזה.</p>
<p>המסקנה היא שיש מידע חיזויי מסוים בתצפיות המקומיות, לצד אי־ודאות אמיתית בזהות העוזר. יש להבחין בין חיזוי פעילות, זיהוי שותף, ומידול השינוי בלמידתו. אין לטעון שהוספת חוזה לבדה תיצור הדדיות.</p>
<p><a href="indistinguishability.json">שתי ההיסטוריות המלאות</a> · <a href="prediction_protocol.json">פרוטוקול החיזוי</a> · <a href="prediction_results.json">תוצאות לפי קבוצה</a> · <a href="../private_reward_index.html">כל רצף המחקר</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table),encoding='utf8')


if __name__=='__main__':main()
