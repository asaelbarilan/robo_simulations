import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('examples/strict_private_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text())
    diag=json.loads((ROOT/'diagnostics.json').read_text())
    fig,ax=plt.subplots(figsize=(8,4))
    labels=[]
    for k,(n,m) in enumerate(( (n,m) for n in (3,6) for m in ('primitive','options'))):
        values=[r['mean_return'] for r in rows if r['name'].startswith(f'n{n}_{m}_')]
        ax.scatter([k]*len(values),values,s=60)
        labels.append(f'{n} robots\n{m}')
    ax.set_xticks(range(4),labels);ax.set_ylabel('Sum of personal returns / 960 seconds')
    ax.set_title('Personal rewards only; each dot is an independent training seed')
    fig.tight_layout();fig.savefig(ROOT/'comparison.png',dpi=160);plt.close(fig)
    table=''
    for d in diag:
        cases=d['cases'];contributions=[a for c in cases for a in c['clean_contributions']]
        mutual=sum(a['own']>1e-6 and a['others']>1e-6 for a in contributions)
        costly=sum(a['own']< -1e-6 and a['others']>1e-6 for a in contributions)
        table+=f"<tr><td>{d['n']}</td><td>{d['method']}</td><td>{d['training_seed']}</td><td>{np.mean([c['baseline']['team_return'] for c in cases]):.1f}</td><td>{np.mean([c['mixed']['team_return'] for c in cases]):.1f}</td><td>{mutual}/{len(contributions)}</td><td>{costly}/{len(contributions)}</td></tr>"
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה מתוך תגמול אישי בלבד</title><style>body{font:19px/1.8 Arial;max-width:950px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:28px}img,video{max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;min-width:700px}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>עזרה שנלמדת מתוך תגמול אישי בלבד — בדיקת המשך</h1>
<p>6 בדצמבר 2026. ה-goal נשאר פעיל. אין משקל חברתי, בונוס לעזרה, שותף מתוכנת להחזיר עזרה או בחירת מודל לפי הצלחה קבוצתית.</p>
<p>באותו עולם תלת־ממדי מתמשך, רובוטים מבצעים משלוחים. משלוח מכניס לרובוט 4 יחידות ומעמיס תשתית משותפת. תחזוקה עולה למבצע 0.4 יחידות וזמן, ומאפשרת משלוחים נוספים לכולם. אלו רובוטים קרקעיים במסלולים קבועים; אין כאן עדיין טיסה, איום או תיקון פיזי מפורט.</p>
<h2>מה השתנה?</h2><p>התגמול והעולם נשארו זהים. בשיטה החדשה (options) ההחלטה מתעדכנת כשפעולת הנסיעה או התחזוקה מסתיימת, באמצעות סכום התגמולים האישיים שהתקבלו בדרך והיוון לפי הזמן שחלף. בשיטה הקודמת (primitive) העדכון נעשה בכל שנייה. אין גישה לתגמולי השותפים בזמן הלמידה.</p>
<p>12 מודלים: 3 ו־6 רובוטים, שתי שיטות, שלושה זרעי אימון חדשים. לכל מודל 30,000 שניות אימון רצופות, ללא איפוס בין משלוחים, ו־10 עולמות הערכה של 960 שניות. כל המודלים מוצגים.</p><img src="comparison.png" alt="תועלת בכל זרע אימון">
<h2>בדיקת ערבוב שותפים והתערבות</h2><p>חמישה עולמות נוספים לכל מודל. ערבוב מחבר מדיניות של אותו תפקיד מקבוצות שונות שהתאמנו עצמאית. בהתערבות מונעים מרובוט אחד לבחור תחזוקה, ומשווים את הכנסתו ואת הכנסת האחרים. המדיניות קפואה; אין התאמה מחדש. המספרים בטורים האחרונים הם מקרי התערבות תלויים, לא ניסויים סטטיסטיים עצמאיים.</p><div class="scroll"><table><tr><th>רובוטים</th><th>שיטה</th><th>זרע</th><th>תועלת מקורית</th><th>ערבוב</th><th>רווח למבצע ולאחרים</th><th>הפסד למבצע ורווח לאחרים</th></tr>TABLE</table></div>
<h2>מה זה אומר ומה עדיין חסר?</h2><p>בשישה רובוטים שינוי ייחוס התגמול בזמן הספיק ללמידת תחזוקה בכל שלושת זרעי האימון שנבדקו. זו עדות ראשונית לכך שקושי בלמידה תרם לכישלון הקודם. בבדיקת מניעת תחזוקה נמצאו 76 מתוך 90 מקרי התערבות שבהם התחזוקה פגעה בהכנסה המצטברת של המבצע והועילה לאחרים לאורך 960 שניות. זה מעניין, אך יכול להעיד גם על מדיניות ניתנת לניצול או למידה שלא התכנסה; אין בכך הוכחה להעדפה אלטרואיסטית פנימית. המדיניות של האחרים קפואה בהתערבות ולכן אינה לומדת להגיב לניצול. שלושה זרעים אינם הוכחת יציבות כללית. נדרשים בקרות תלות ומידע, תקציבי אימון נוספים, בדיקת ניצול ושינוי שותפים, וניתוח רווח אישי לאורך אופקים ארוכים יותר.</p>
<p>התצפיות כוללות מצב אישי, מד עומס ונורית פעילות תחזוקה ציבורית. אין הודעות בין רובוטים; עדיין יש מידע ציבורי אידיאלי, ולכן אין לטעון שעזרה נלמדה ללא מידע על פעילות הקבוצה.</p>
<p><a href="replay_n6_alpha0/index.html">סרטון: שישה רובוטים, תגמול אישי בלבד</a> · <a href="protocol.json">פרוטוקול וחתימות קוד</a> · <a href="diagnostics.json">תוצאות התערבות מלאות</a></p>
<p>בסיס מתודולוגי: <a href="https://www.sciencedirect.com/science/article/pii/S0004370299000521">Sutton, Precup &amp; Singh (1999), temporal abstraction</a>. זהו שימוש אבחוני בשיטה מוכרת, לא טענת מקוריות. ההנחות להבטחות התכנסות במודל מרקובי אינן מתקיימות אוטומטית במשחק הנצפה חלקית שלנו.</p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table),encoding='utf8')


if __name__=='__main__':main()
