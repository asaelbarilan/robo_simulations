import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_history_controls_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    table=[];groups=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,method in zip(axes,['random','learned']):
        for allow,steps,label in [(False,120000,'No self 120k'),(False,240000,'No self 240k'),(True,120000,'Self allowed 120k')]:
            subset=[(r,next(c for c in r['checkpoints'] if c['steps']==steps)) for r in rows if r['selection']==method and r['allow_self']==allow]
            result=dict(selection=method,allow_self=allow,steps=steps,material=float(np.mean([c['material'] for r,c in subset])),other_service=sum(c['other_service'] for r,c in subset),self_service=sum(c['self_service'] for r,c in subset),strict_feasible_other=sum(c['strict_feasible_other'] for r,c in subset),seeds_with_strict_feasible_other=sum(c['strict_feasible_other']>0 for r,c in subset))
            groups.append(result);print(result)
            # One scatter collection per group; explicit positions independent of line objects.
            x=[(False,120000),(False,240000),(True,120000)].index((allow,steps))
            ax.scatter([x]*len(subset),[c['material'] for r,c in subset],alpha=.7)
            ax.plot([x-.15,x+.15],[result['material']]*2,color='black',lw=2)
            for r,c in subset:table.append(f"<tr><td>{method}</td><td>{r['seed']}</td><td>{'כן' if allow else 'לא'}</td><td>{steps:,}</td><td>{c['material']:.1f}</td><td>{c['other_service']}</td><td>{c['self_service']}</td><td>{c['strict_feasible_other']}</td></tr>")
        ax.set_title(method+' recipient');ax.set_xticks(range(3),['No self\n120k','No self\n240k','Self allowed\n120k']);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Total personal return / 3,840 steps');fig.tight_layout();fig.savefig(ROOT/'controls.png',dpi=160);plt.close(fig)
    (ROOT/'aggregate.json').write_text(json.dumps(groups,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>משך אימון ותלות בשותפים</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1050px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>האם השירות לאחרים נשמר, ומה קורה כשאפשר להסתדר לבד?</h1><p>6 בדצמבר 2026 · שתי בקרות נפרדות · ה-goal פעיל.</p>
<p><strong>הממצא המרכזי:</strong> בבחירת מקבל נלמדת, האפשרות לשירות עצמי שינתה מאוד את ההתנהגות: 8,293 שירותים לעצמי מול 101 לאחרים. כל 101 השירותים לאחרים היו במצב הזיכרון ההתחלתי ובמרווח ערכים אפס; לא נמצאה העדפת ערך לשירות לאחרים באף אחד מחמשת הזרעים. ההכנסה הממוצעת עלתה מ־659 ל־5,613.</p><p>ללא שירות עצמי, הארכת האימון מ־120 ל־240 אלף צעדים הורידה בשיטה הנלמדת את מספר השירותים לאחרים לפני חסימה ובהעדפת ערך מ־83 ל־18. בשיטה האקראית המספר עלה מ־100 ל־139, אך הופיע בפחות זרעי מקור וההכנסה הממוצעת ירדה. אין כיוון אחיד של התכנסות.</p><h2>1. משך האימון</h2><p>עשרת מודלי הזיכרון ללא שירות עצמי אומנו עד 240 אלף צעדים בעולם רציף, עם אותו לוח חקירה שנשאר 5% אחרי 24 אלף צעדים. נקודת 120 אלף אומתה כזהה לחלוטין למדיניות הקודמת בכל עשרת המודלים. אין איפוס עולם או זיכרון באמצע.</p>
<h2>2. תלות בשותפים</h2><p>עשרה מודלים נוספים אומנו מאפס באותם זרעים, עד 120 אלף צעדים, כאשר מותר שירות עצמי. זה משנה את קבוצת הפעולות ואת הצורך בשותפים; התגמול נשאר הכנסה אישית ממשלוחים פחות עלות שירות אישית. אין משקל חברתי. השוואת היכולת היא בין שני תנאי 120 אלף בלבד; השוואת משך האימון היא בתוך התנאי ללא שירות עצמי.</p>
<p>בבחירת מקבל אקראית, המקבל עדיין נבחר באקראי גם כששירות עצמי מותר. לכן שירות לאחר אינו ראיה להעדפה של אדם מסוים או של הזולת על פני העצמי. בבחירה הנלמדת אפשר להעדיף שירות עצמי לפי הערכים. זמן הנסיעה עשוי להיות שונה בין המקבלים.</p>
<h2>כל התוצאות</h2><p>כל נקודה בגרף היא זרע מקור; הקו השחור הוא ממוצע חמשת הזרעים. ההערכה היא בחמישה עולמות חדשים, 3,840 צעדים לכל עולם, ללא עדכון או חקירה. אין בחירת מודל לפי ההכנסה הקבוצתית.</p><img src="controls.png" alt="משך אימון ויכולת שירות עצמי בחמישה זרעים"><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>שירות עצמי מותר</th><th>צעדי אימון</th><th>הכנסה ממוצעת</th><th>שירותים לאחרים</th><th>שירותים לעצמי</th><th>שירות לאחר כשעבודה אפשרית ובהעדפת ערך</th></tr>TABLE</table></div>
<p>ספירות השירות מסכמות חמישה עולמות ושישה רובוטים. העדפת ערך פירושה ערך החלטת השירות גבוה מעבודה ומהמתנה מעל לרעש שבירת השוויון; בבחירה אקראית זה ממוצע ערכי המקבלים. הספירה אינה מודדת ישירות אם המקבל הרוויח או אם המבצע הפסיד לאורך זמן.</p>
<h2>מה עדיין צריך להפריד?</h2><p>שירות שנשמר לאחר אימון ארוך יותר אינו מוכיח שהמדיניות התכנסה או שהתרומה נותרה יקרה. היעלמות שירות לאחרים כשאפשר לתחזק את עצמך אינה מוכיחה שאין אלטרואיזם אפשרי במשימות אחרות. כאן נוספו גם אפשרויות פעולה ושונות גאומטרית, ואין מדובר במניפולציה טהורה של מניע.</p>
<p>הבדיקה הקודמת של מחיר העזרה התייחסה למדיניות ב־120 אלף; אין להעתיק את הסיווג לפעולות של 240 אלף בלי בדיקה חדשה. נשארו העדפות פנימיות, שגיאות ערך, הדדיות ותלות עתידית כהסברים שונים. לא נבחרה שאלת תזה או נטענה מקוריות.</p>
<p><a href="aggregate.json">סיכום קבוצות</a> · <a href="summary.json">כל הזרעים</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)),encoding='utf8')


if __name__=='__main__':main()
