import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/private_history_adaptation_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==120
    aggregates=[];table='';fig,axes=plt.subplots(1,2,figsize=(10,4))
    for j,mode in enumerate(('frozen_exploring','adapting')):
        for history in (False,True):
            v=[r for r in rows if r['history']==history and r['mode']==mode]
            axes[j].scatter([r['own_change'] for r in v],[r['others_change'] for r in v],label='history' if history else 'no history',alpha=.65)
            for seed in range(1101,1106):
                selected=[r for r in v if r['seed']==seed]
                gain=sum(r['own_change']>1e-6 and r['others_change']< -1e-6 for r in selected)
                own=float(np.mean([r['own_change'] for r in selected]));other=float(np.mean([r['others_change'] for r in selected]))
                before=float(np.mean([r['before_return'] for r in selected]));after=float(np.mean([r['after_return'] for r in selected]))
                aggregates.append(dict(history=history,mode=mode,seed=seed,gain_other_loss=gain,cases=6,own=own,others=other,before=before,after=after))
                table+=f"<tr><td>{seed}</td><td>{'עם' if history else 'ללא'}</td><td>{'לומדים' if mode=='adapting' else 'קפואים וחוקרים'}</td><td>{gain}/6</td><td>{own:.1f}</td><td>{other:.1f}</td><td>{before:.1f}</td><td>{after:.1f}</td></tr>"
        axes[j].axhline(0,color='gray',lw=1);axes[j].axvline(0,color='gray',lw=1)
        axes[j].set(title=mode,xlabel='Focal income change',ylabel='Others income change');axes[j].legend()
    fig.tight_layout();fig.savefig(ROOT/'adaptation.png',dpi=160);plt.close(fig)
    summary=[]
    for history in (False,True):
        for mode in ('frozen_exploring','adapting'):
            selected=[r for r in aggregates if r['history']==history and r['mode']==mode]
            summary.append(dict(history=history,mode=mode,gain_other_loss=sum(r['gain_other_loss'] for r in selected),cases=30,
                                mean_after=float(np.mean([r['after'] for r in selected])),mean_before=float(np.mean([r['before'] for r in selected]))))
    (ROOT/'aggregate.json').write_text(json.dumps(dict(by_seed=aggregates,summary=summary),indent=2))
    opening=''.join(f"<li>{'עם' if r['history'] else 'ללא'} זיכרון, {'שותפים לומדים' if r['mode']=='adapting' else 'שותפים קפואים וחוקרים'}: רווח לחדש והפסד לאחרים ב־{r['gain_other_loss']} מתוך 30 הרכבים.</li>" for r in summary)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>האם הזיכרון מגן מפני ניצול?</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1000px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>זיכרון מקומי מול שותף חדש שלומד</h1><p>6 בדצמבר 2026. המטרה המחקרית פעילה. התגמול נשאר אישי בלבד בכל שלבי האימון.</p><ul>OPENING</ul>
<p><strong>הממצא המרכזי:</strong> הקבוצות עם זיכרון שמרו על הכנסה קבוצתית גבוהה לאחר ההחלפה, אבל אין בבדיקה עדות שהזיכרון מגן מפני רווח של שותף על חשבון האחרים. זה קרה במחצית ההרכבים עם הזיכרון, בשני תנאי השותפים. אין להסיק שהזיכרון גורם לניצול מהשוואת הספירות בלבד: ביצועי המקור שונים, ובקבוצות ללא זיכרון לעיתים נוצר הפסד לשני הצדדים.</p>
<h2>מה בדיוק נבדק?</h2><p>חמש קבוצות מקור עם זיכרון וחמש בלעדיו. כל קבוצה כוללת שישה רובוטים ומתאמנת 120 אלף שניות. לאחר מכן בכל הרצה מוחקים את טבלת הלמידה של רובוט אחד. הרובוט החדש לומד במשך 30 אלף שניות עם שותפים שהטבלאות שלהם קפואות או עם שותפים שממשיכים ללמוד. בשני התנאים לכל הרובוטים אותו לוח זמנים של חקירת פעולות.</p>
<p>נבדקו כל ששת התפקידים בכל חמשת הזרעים ובשני סוגי הזיכרון: 120 הרצות התאמה, אך רק חמישה זרעי מקור לכל סוג זיכרון. כל התאמה מתחילה עולם חדש והיסטוריה ריקה; אין טענה להחלפה רציפה באמצע עולם האימון. הזיכרון כולל פעולה קודמת של הרובוט וכיוון השינוי בעומס; אין זיהוי שותף, הכנסות של אחרים או הודעות.</p>
<p>ההערכה משווה להכנסה בקבוצת המקור באותם חמישה עולמות חדשים של 1,920 שניות. הנתונים מציגים סכומי הכנסה ללא היוון; מטרת האימון עצמה מהוונת. רווח של החדש על חשבון האחרים הוא מדד אבחוני, לא הוכחה לכוונת ניצול או לתגובה מיטבית.</p>
<img src="adaptation.png" alt="שינוי בהכנסת החדש ובשותפים עם ובלי זיכרון">
<div class="scroll"><table><tr><th>זרע</th><th>זיכרון</th><th>שותפים</th><th>רווח חדש, הפסד אחרים</th><th>שינוי אישי</th><th>שינוי לאחרים</th><th>תועלת מקורית</th><th>אחרי התאמה</th></tr>TABLE</table></div>
<h2>איך לפרש בזהירות?</h2><p>קבוצת המקור 1105 ללא זיכרון כמעט קרסה עוד לפני ההחלפה. היא נשארה בניסוי, ולא הוסרה כי הייתה לא מוצלחת. שיפור ממנה יכול להיות התאוששות ממשבר ולא עזרה יציבה. לכן חשוב לבחון את שורות הזרעים ואת התועלות המוחלטות, ולא רק את סך מקרי הרווח על חשבון אחרים.</p>
<p>השותף החדש הוא מאותה משפחת לומדים ובעל אותו סוג זיכרון כמו הקבוצה. אין כאן חסינות לכל סוגי השותפים. ירידה במספר המקרים שבהם החדש מרוויח על חשבון האחרים אינה מספיקה כדי להוכיח הגנה מפני ניצול: ייתכן ששניהם פשוט לומדים פחות טוב, או שהכנסה התחלתית גבוהה יותר משאירה פחות מקום לשיפור.</p>
<p>גם הצלחה במשימה אינה הוכחה להדדיות. הרובוטים אינם זוכרים מי עזר להם. יש להפריד שיפור בתזמון משאבים, תגובה למצב הסביבה, השפעה על למידת שותפים והעדפה אלטרואיסטית פנימית. המטרה נשארת פתוחה.</p>
<p><a href="../private_local_history_v1/index.html">ניסוי הזיכרון המקורי</a> · <a href="protocol.json">פרוטוקול</a> · <a href="summary.json">כל 120 התוצאות</a> · <a href="aggregate.json">סיכום לפי זרע</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table).replace('OPENING',opening),encoding='utf8')
    print(json.dumps(summary))


if __name__=='__main__':main()
