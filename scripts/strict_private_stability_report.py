import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/strict_private_stability_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text())
    actions=json.loads(Path('examples/strict_private_action_v1/results.json').read_text())
    assert len(rows)==36
    assert len(actions['missing'])==9
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=['shared + lamp','shared, no lamp','private resources','no obstruction']
    conditions=['shared_activity1','shared_activity0','private_activity1','clear_activity1']
    table=''
    for j,(key,label) in enumerate(zip(conditions,labels)):
        for seed in (1001,1002,1003):
            selected=sorted([r for r in rows if r['name']==f'{key}_seed{seed}'],key=lambda r:r['step'])
            axes[0].plot([r['step']/1000 for r in selected],[r['mean_return']/3840 for r in selected],alpha=.6,color=f'C{j}',label=label if seed==1001 else None)
        last=[r for r in rows if r['name'].startswith(key) and r['step']==120000]
        axes[1].scatter([j]*3,[r['mean_cleans'] for r in last],color=f'C{j}')
        table+=f"<tr><td>{label}</td><td>{', '.join(str(round(r['mean_return'],1)) for r in last)}</td><td>{', '.join(str(round(r['mean_cleans'],1)) for r in last)}</td></tr>"
    axes[0].set(xlabel='Training seconds (thousands)',ylabel='Material return / evaluation second');axes[0].legend(fontsize=8)
    axes[1].set_xticks(range(4),labels,rotation=20);axes[1].set_ylabel('Clean actions / 3840 seconds')
    fig.tight_layout();fig.savefig(ROOT/'stability.png',dpi=160);plt.close(fig)
    action_table='';summary=[]
    for horizon in (96,960,3840):
        data=[c['difference'][str(horizon)] for c in actions['cases']]
        mutual=sum(x['own']>1e-6 and x['others']>1e-6 for x in data)
        costly=sum(x['own']< -1e-6 and x['others']>1e-6 for x in data)
        discounted_costly=sum(x['discounted_own']< -1e-6 and x['discounted_others']>1e-6 for x in data)
        summary.append(dict(horizon=horizon,cases=len(data),mutual=mutual,costly=costly,discounted_costly=discounted_costly))
        action_table+=f'<tr><td>{horizon}</td><td>{len(data)}</td><td>{mutual}</td><td>{costly}</td><td>{discounted_costly}</td></tr>'
    (ROOT/'action_summary.json').write_text(json.dumps(summary,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>יציבות העזרה — תגמול אישי בלבד</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}table{border-collapse:collapse;min-width:650px}td,th{padding:10px;border:1px solid #bac6d5}.scroll{overflow:auto}a{color:#174c9b}</style>
<h1>האם העזרה נשמרת? בדיקות המשך</h1><p>6 בדצמבר 2026. ה-goal פעיל. בכל האימונים כאן התגמול הוא ההכנסה האישית בלבד: משלוח מכניס 4, התחלת תחזוקה עולה 0.4 וגם זמן. אין בונוס לעזרה או משקל חברתי.</p>
<h2>אותה למידה, אימון ארוך יותר</h2><p>שישה רובוטים, 12 מסלולי אימון, 3 זרעים לכל תנאי, 120,000 שניות רצופות. נשמרו נקודות בדיקה ב־30,000, 60,000 ו־120,000, ללא איפוס מצב או שינוי התגמול. ההסתברות לחקירה יורדת לפי לוח הזמנים המקורי ונשארת 5%. נבדקה זהות מלאה של טבלאות הלמידה ב־30,000 לאימון המקורי בתנאי המשותף עם נורית.</p>
<p>כל נקודת בדיקה נבחנה בחמישה עולמות חדשים של 3,840 שניות. אלו מדידות חוזרות של אותם מסלולי אימון, לא 36 אימונים עצמאיים. אין בחירת מודל לפי הצלחה קבוצתית. הסרת הנורית מסתירה פעילות תחזוקה מפורשת, אך מד העומס המשותף עדיין גלוי. במשאבים פרטיים אין תלות פיזית, אך הנורית הציבורית עדיין גלויה.</p>
<img src="stability.png" alt="תוצאות לאורך האימון ופעולות תחזוקה"><div class="scroll"><table><tr><th>תנאי</th><th>תועלת סופית בשלושת הזרעים</th><th>פעולות תחזוקה בשלושת הזרעים</th></tr>TABLE</table></div>
<h2>עזרה אחת מול דילוג אחד</h2><p>הבדיקה הקודמת מנעה את כל פעולות התחזוקה של רובוט לאורך הריצה. כאן משווים מאותו מצב את החלטת התחזוקה הראשונה של כל רובוט מול בחירת עבודה פעם אחת; אחריה שתי הזרועות חוזרות לאותה מדיניות. הזרעים והחלטות שבירת השוויון תואמים. שלושה זרעי אימון כפול שלושה עולמות, עד שישה רובוטים: לכל היותר 54 מקרים תלויים. נבחרה ההזדמנות הראשונה, לא ההזדמנות המועילה ביותר.</p>
<div class="scroll"><table><tr><th>אופק בשניות</th><th>מקרים</th><th>רווח למבצע ולאחרים</th><th>הפסד למבצע ורווח לאחרים</th><th>הפסד למבצע ורווח לאחרים, בהיוון</th></tr>ACTIONS</table></div>
<p>היוון של 0.99 לשנייה הוא מטרת הלמידה; סכום ההכנסות ללא היוון הוא מדד נפרד. הגדרת התנהגות כיקרה חייבת לציין אופק וחלופה. השפעה של פעולה בודדת אינה זהה להשפעה של שינוי המדיניות כולה.</p>
<h2>מה עדיין לא הוכח</h2><p>הישרדות ההתנהגות באימון ממושך אינה הוכחה לשיווי משקל או להעדפה אלטרואיסטית. השותפים קפואים בהערכות ובהתערבויות. עדיין צריך לבדוק הסתגלות לשותף מנצל, זיכרון ותלות בהיסטוריית השותפים. תועלת של עזרה בתשתית משותפת אינה מחייבת שהרובוט מייצג את רווחת האחרים.</p><p>זהו מודל רובוטים קרקעיים במסלולים קבועים בסביבה התלת־ממדית, ללא טיסה או איום. אין טענת מקוריות או בחירת שאלת תזה.</p>
<p><a href="../strict_private_v1/index.html">הניסוי המקורי והסרטון</a> · <a href="protocol.json">פרוטוקול יציבות</a> · <a href="../strict_private_action_v1/protocol.json">פרוטוקול התערבות בודדת</a> · <a href="../strict_private_action_v1/results.json">נתונים מלאים</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table).replace('ACTIONS',action_table),encoding='utf8')
    print(json.dumps(summary))


if __name__=='__main__':main()
