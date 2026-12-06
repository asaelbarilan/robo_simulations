import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/private_partner_adaptation_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text())
    assert len(rows)==36
    controls=json.loads(Path('examples/private_partner_exploration_v1/summary.json').read_text())
    assert len(controls)==18
    rows+=controls
    fig,ax=plt.subplots(figsize=(7,5))
    table='';totals=[]
    for mode,label,color in [('frozen_partners','Frozen learned partners','C0'),('adapting_partners','Adapting learned partners','C1'),('frozen_exploring_partners','Frozen, exploration matched','C2')]:
        values=[r for r in rows if r['mode']==mode]
        ax.scatter([r['own_change'] for r in values],[r['others_change'] for r in values],label=label,color=color,alpha=.75)
        for seed in (1001,1002,1003):
            v=[r for r in values if r['seed']==seed]
            gain=sum(r['own_change']>1e-6 for r in v)
            exploit=sum(r['own_change']>1e-6 and r['others_change']< -1e-6 for r in v)
            summary=dict(seed=seed,mode=mode,focal_gain_cases=gain,focal_gain_others_loss_cases=exploit,
                         own_mean=float(np.mean([r['own_change'] for r in v])),
                         others_mean=float(np.mean([r['others_change'] for r in v])))
            totals.append(summary)
            hebrew={'frozen_partners':'קפואים','adapting_partners':'לומדים','frozen_exploring_partners':'קפואים עם חקירה'}[mode]
            table+=f"<tr><td>{seed}</td><td>{hebrew}</td><td>{gain}/6</td><td>{exploit}/6</td><td>{summary['own_mean']:.1f}</td><td>{summary['others_mean']:.1f}</td></tr>"
    ax.axhline(0,color='gray',linewidth=1);ax.axvline(0,color='gray',linewidth=1)
    ax.set(xlabel='Change in focal personal income',ylabel='Change in other agents income',title='Fresh learner replacing one learned actor; own rewards only')
    ax.legend();fig.tight_layout();fig.savefig(ROOT/'adaptation.png',dpi=160);plt.close(fig)
    (ROOT/'aggregate.json').write_text(json.dumps(totals,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>למידה מול שותפים מסתגלים</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:750px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>האם אפשר ללמוד לנצל את העזרה?</h1><p>בדיקת המשך, 6 בדצמבר 2026. המטרה המחקרית עדיין פעילה. כל הרובוטים לומדים רק מהכנסתם האישית. לא הוגדרה פעולה מיוחדת של ניצול ולא הוכתב סירוב לעזור.</p>
<p><strong>התוצאה:</strong> מול שותפים קפואים נמצאו 9 מתוך 18 הרכבים שבהם החדש הרוויח והאחרים הפסידו; מול שותפים מסתגלים נמצאו 6 מתוך 18, כולם בקבוצת המקור השלישית. בבקרת השותפים הקפואים עם חקירה נמצאו 9 מתוך 18. אין כאן ראיה להדדיות יציבה או לענישה שנלמדה: ההבדלים בין קבוצות המקור גדולים, ולעיתים ההסתגלות מפחיתה גם את הכנסות החדש וגם את הכנסות האחרים.</p>
<h2>מה עשינו</h2><p>לקחנו את שלוש הקבוצות של שישה רובוטים אחרי 120,000 שניות אימון. בכל פעם החלפנו את טבלת הלמידה של רובוט אחד בטבלה ריקה, והשארנו את הידע של חמשת שותפיו. בדקנו כל אחד מששת התפקידים, בלי לבחור מראש את מי שקל לנצל.</p>
<p>במחצית ההרצות רק הרובוט החדש למד והשותפים היו קפואים; במחצית השנייה גם השותפים המשיכו ללמוד מהכנסתם האישית. כל התאמה נמשכה 30,000 שניות בעולם רציף חדש. אלה 36 הרצות התאמה שמבוססות על שלוש קבוצות מקור, לא 36 קבוצות מקור עצמאיות. מצב המשאבים והמיקום מתאפס בתחילת בדיקת ההתאמה: זו אינה החלפה רציפה באמצע העולם המקורי.</p>
<p>לאחר שהתחילו להגיע תוצאות הוגדרה בקרת המשך נוספת לכל 18 צירופי הזרע והתפקיד: השותפים קפואים אך חוקרים בדיוק לפי אותו לוח זמנים של הסתברות חקירה כמו השותפים הלומדים. בקרה זו לא הוגדרה לפני הניסוי הראשון, והיא מוצגת בנפרד עם פרוטוקול משלה. בסך הכול 54 הרצות התאמה.</p>
<p>ההערכה נעשתה בחמישה עולמות חדשים של 1,920 שניות לכל הרכב, מול הקבוצה המקורית באותם עולמות. שיפור בהכנסת הרובוט החדש ופגיעה באחרים הוא סימן אפשרי לניצול; הוא אינו מוכיח מניע או כוונה.</p><img src="adaptation.png" alt="שינוי בהכנסה האישית מול שינוי בהכנסת השותפים">
<div class="scroll"><table><tr><th>זרע מקור</th><th>שותפים</th><th>הרובוט הרוויח יותר</th><th>הרוויח והאחרים הפסידו</th><th>שינוי אישי ממוצע</th><th>שינוי לאחרים</th></tr>TABLE</table></div>
<h2>גבולות המסקנה</h2><p>הסוכנים כאן אינם זוכרים מי עזר להם ואינם מייצגים מוניטין. שינוי בהתנהגות השותפים יכול לנבוע ממצב התשתית, מחקירה נוספת או מלמידה לא יציבה. אין להסיק ממנו ענישה מכוונת או הדדיות. יש להשוות למידת שותפים גם לבקרת החקירה, ולא רק לשותפים הקפואים שאינם חוקרים.</p>
<p>זהו חיפוש באמצעות לומד מסוים, לא חישוב תגובה מיטבית או הוכחת שיווי משקל. כישלון למצוא שיפור אינו מוכיח שאין דרך לנצל. שיפור במדד הכנסה ללא היוון אינו בהכרח שיפור במטרת הלמידה המהוונת.</p>
<p>הבדיקה הבאה צריכה לבחון אם זיכרון מקומי ומידול תגובות שותפים מועילים. אין תגמול חברתי או מנגנון הדדיות מתוכנת, ולא נטענת העדפה אלטרואיסטית פנימית.</p>
<p><a href="../strict_private_stability_v1/index.html">בדיקות יציבות והתערבות</a> · <a href="protocol.json">פרוטוקול</a> · <a href="summary.json">כל תוצאות ההתאמה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table),encoding='utf8')
    print(json.dumps(totals))


if __name__=='__main__':main()
