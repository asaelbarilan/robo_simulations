import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_stability_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text())
    mixes=json.loads((ROOT/'mixed.json').read_text())
    refs=json.loads((ROOT/'matched_sources.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    table=[]
    for ax,method in zip(axes,['random','learned']):
        for row in rows:
            if not row['name'].startswith(method):continue
            points=[]
            for cp in row['checkpoints']:
                ev=cp['evaluation'];mean=np.mean([v['team_return'] for v in ev])
                matched_ev=next(x['evaluation'] for x in refs if x['selection']==method and x['steps']==cp['steps'] and x['seed']==int(row['name'].split('_')[-1]))
                points.append(np.mean([v['team_return'] for v in matched_ev]))
                services=np.mean([sum(v['cleans']) for v in ev])
                table.append(f"<tr><td>{row['name']}</td><td>{cp['steps']:,}</td><td>{mean:.1f}</td><td>{services:.1f}</td></tr>")
            ax.plot([30,60,120],points,'o-',label=row['name'].split('_')[-1])
        for offset in range(3):
            m=[x for x in mixes if x['selection']==method and x['offset']==offset]
            ax.plot([x['steps']/1000 for x in m],[np.mean([v['team_return'] for v in x['evaluation']]) for x in m],':',alpha=.6,label=f'mix {offset}')
        ax.set_title(method+' recipient');ax.set_xlabel('Training steps (thousands)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[0].set_ylabel('Total personal returns / 1,920 steps')
    fig.tight_layout();fig.savefig(ROOT/'stability.png',dpi=160);plt.close(fig)
    refs=json.loads((ROOT/'matched_sources.json').read_text()); matched=[]
    for method in ['random','learned']:
        for steps in [30000,60000,120000]:
            original=np.mean([e['team_return'] for x in refs if x['selection']==method and x['steps']==steps for e in x['evaluation']])
            mixed=np.mean([e['team_return'] for x in mixes if x['selection']==method and x['steps']==steps for e in x['evaluation']])
            matched.append(f'<tr><td>{method}</td><td>{steps:,}</td><td>{original:.1f}</td><td>{mixed:.1f}</td><td>{mixed-original:.1f}</td></tr>')
    mt=[]
    for x in mixes:
        vals=[e['team_return'] for e in x['evaluation']]
        mt.append(f"<tr><td>{x['selection']}</td><td>{x['steps']:,}</td><td>{x['offset']}</td><td>{np.mean(vals):.1f}</td><td>{min(vals):.1f}–{max(vals):.1f}</td></tr>")
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>האם העזרה נשמרת?</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;min-width:650px}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}code{direction:ltr;unicode-bidi:isolate}</style>
<h1>העזרה נלמדת — אבל עד כמה היא יציבה?</h1><p>6 בדצמבר 2026 · המשך לפיילוט השירות הממוקד · ה-goal פעיל.</p>
<p><strong>התוצאה:</strong> ההחלטה לשרת אחרים עם מקבל אקראי נשארה פעילה בכל שלושת זרעי האימון עד 120 אלף צעדים. בחירת מקבל נלמדת הייתה תנודתית: הריצה שנכשלה התאוששה, ריצה אחרת הידרדרה והתאוששה, ושלישית הידרדרה בהמשך. ערבוב רובוטים מקבוצות שונות לא הבטיח שימור ביצועים.</p>
<h2>מה בדיוק נבדק?</h2><p>שישה רובוטים קרקעיים בסביבת התלת־ממד הקיימת, ללא שירות עצמי. רובוט יכול לנסוע לעמדת מסלול של אחר ולתחזק אותו. כל אחד לומד רק מהתגמול האישי: 4 לכל משלוח שלו, פחות 0.4 לכל תחילת שירות שלו. אין משקל חברתי, בונוס לעזרה או שותף מתוכנת.</p>
<p>ששת מסלולי האימון ממשיכים בעולם רציף עד 120,000 צעדים. קצב החקירה זהה לפיילוט: יורד עד 24 אלף ואז נשאר 0.05. המדיניות ב־30 אלף אומתה כזהה לחלוטין לקבצי הפיילוט בכל ששת המסלולים. אין איפוס העולם או הלמידה בנקודות המדידה.</p>
<p>כל נקודת מדידה הוערכה בחמישה עולמות חדשים במשך 1,920 צעדים ללא חקירה. אלה עדיין שלושה זרעי אימון לכל שיטה; נקודות הזמן והעולמות אינם זרעי אימון נוספים. סכום התגמולים מוצג למדידה בלבד ואינו יעד הלמידה או קריטריון לבחירת מודל.</p>
<img src="stability.png" alt="תועלת בשלוש נקודות אימון, קבוצות מקור ומעורבות באותם עולמות">
<p>הגרף משווה מקור וערבוב באותם עולמות 3800000–3800004. טבלת קבוצות המקור הבאה מציגה בנפרד את ההערכה הראשונית בעולמות 3700000–3700004.</p><h2>קבוצות המקור</h2><div class="scroll"><table><tr><th>שיטה וזרע</th><th>צעדי אימון</th><th>סכום תועלות</th><th>מספר שירותים</th></tr>ROWS</table></div>
<h2>שותפים שלא אומנו יחד</h2><p>בכל קבוצה מעורבת נבחר הרובוט בתפקיד i מאחת משלוש קבוצות המקור לפי סבב קבוע. נבדקו כל שלוש ההזזות, בלי בחירה לפי הצלחה. הרובוט שומר על תפקידו ועל הגאומטריה של מסלולו. המדיניות קפואה: זה מבחן התאמה לשותפים חדשים, לא מבחן הסתגלות בלמידה.</p>
<div class="scroll"><table><tr><th>בחירה</th><th>צעדים</th><th>הזזת מקורות</th><th>תועלת ממוצעת</th><th>טווח בחמשת העולמות</th></tr>MIXES</table></div>
<p>ב־120 אלף צעדים, הקבוצות המעורבות בבחירה האקראית הגיעו לממוצעים 2,062–2,367; בבחירה הנלמדת 639–1,771. נוספה הערכה של כל קבוצות המקור בדיוק באותם חמשת עולמות הערבוב; ההשוואה בטבלה הבאה היא ממוצע של שלוש קבוצות מקור מול שלוש קבוצות מעורבות, תוך שמירה על תפקידי הרובוטים. ההרכבים חולקים מודלים ואינם חזרות עצמאיות.</p>
<h2>השוואה באותם עולמות</h2><div class="scroll"><table><tr><th>בחירה</th><th>צעדים</th><th>מקור</th><th>מעורב</th><th>הפרש</th></tr>MATCHED</table></div><h2>מה למדנו ומה עדיין פתוח?</h2><p>אפשר לשמר פעולת שירות לאחרים מתוך תגמול אישי בלבד לאורך האימון הזה. אין עדיין ראיה שהרובוט מחזיר טובה למי שעזר לו, שהמדיניות עמידה לניצול או שהאימון התכנס. הבחירה הנלמדת אינה שיפור מובטח; השיטות שונות גם בייצוג ערכי הפעולות, ולכן אין לייחס את הפער רק ליכולת לבחור שותף.</p>
<p>נותרו בדיקת שותף שמתחיל ללמוד מחדש, המשך הסתגלות השאר, זרעים נוספים ובקרת זמני נסיעה. האיסור על שירות עצמי הוא אילוץ מופשט; מדי העומס גלויים אידיאלית ואין התנגשויות או פיזיקת תיקון. אין כאן עדיין הדגמת רחפנים תחת איום.</p>
<p><a href="../directed_facility_v1/index.html">הפיילוט והסרטונים</a> · <a href="../private_reward_index.html">כל שלבי החקירה</a> · <a href="protocol.json">פרוטוקול</a> · <a href="summary.json">תוצאות מקור</a> · <a href="mixed.json">תוצאות ערבוב</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('ROWS',''.join(table)).replace('MIXES',''.join(mt)).replace('MATCHED',''.join(matched)),encoding='utf8')


if __name__=='__main__':main()
