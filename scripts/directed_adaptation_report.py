import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_adaptation_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==72
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    summary=[];detail=[];seed_rows=[]
    for method in ['random','learned']:
        for seed in [1201,1202,1203]:
            group=[x for x in rows if x['selection']==method and x['seed']==seed]
            before=np.mean([x['before_return'] for x in group])
            frozen=np.mean([x['after_return'] for x in group if x['mode']=='frozen_exploring'])
            adapting=np.mean([x['after_return'] for x in group if x['mode']=='adapting'])
            seed_rows.append(f'<tr><td>{method}</td><td>{seed}</td><td>{before:.1f}</td><td>{frozen:.1f}</td><td>{adapting:.1f}</td></tr>')
    for ax,method in zip(axes,['random','learned']):
        for mode,marker in [('frozen_exploring','o'),('adapting','x')]:
            r=[x for x in rows if x['selection']==method and x['mode']==mode]
            ax.scatter([x['own_change'] for x in r],[x['others_change'] for x in r],label=mode,marker=marker)
            exploit=sum(x['own_change']>1e-6 and x['others_change']< -1e-6 for x in r)
            serve=sum(x['own_removed']>0 for x in r)
            summary.append(f"<tr><td>{method}</td><td>{mode}</td><td>{np.mean([x['before_return'] for x in r]):.1f}</td><td>{np.mean([x['after_return'] for x in r]):.1f}</td><td>{exploit}/18</td><td>{serve}/18</td></tr>")
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8);ax.set_title(method+' recipient');ax.set_xlabel('Newcomer return change');ax.set_ylabel('Other five return change');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'changes.png',dpi=160);plt.close(fig)
    for x in rows:
        detail.append(f"<tr><td>{x['selection']}</td><td>{x['seed']}</td><td>{x['actor']}</td><td>{x['mode']}</td><td>{x['own_change']:.1f}</td><td>{x['others_change']:.1f}</td><td>{x['own_services']:.1f}</td></tr>")
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שותף חדש שלומד</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;min-width:900px}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>האם רובוט חדש לומד לתרום לקבוצה?</h1><p>6 בדצמבר 2026 · 72 הרצות החלפת לומד · ה-goal פעיל.</p>
<p><strong>הממצא:</strong> החדש ביצע שירות מועיל ב־15 מתוך 18 הרצות עם מקבל אקראי ושותפים קפואים, וב־14 עם שותפים לומדים. בבחירת מקבל נלמדת המספרים היו 9 ו־8. המשך למידת השותפים הוריד את התועלת הממוצעת בשתי השיטות; עצם הלמידה יחד אינה מבטיחה הדדיות יציבה.</p><h2>הבדיקה</h2><p>לקחנו את כל שש קבוצות המקור אחרי 120 אלף צעדים. בכל הרצה איפסנו את פונקציית הערך של אחד מששת הרובוטים ואימנו עוד 30 אלף צעדים בעולם חדש ומתמשך. נבדקו כל התפקידים וכל שלושת הזרעים לכל שיטת בחירה.</p>
<p>בשני התנאים כל ששת הרובוטים חוקרים פעולות באותו לוח זמנים. בתנאי frozen_exploring רק החדש מעדכן את ערכיו; בתנאי adapting גם חמשת האחרים מעדכנים. הפונקציות של השותפים הקפואים אומתו כזהות למקור. אין שותף מתוכנת להחזיר טובה ואין תגמול חברתי: כל רובוט לומד רק מהמשלוחים שלו ומעלות השירות שהוא מבצע.</p>
<p>לפני ואחרי ההסתגלות נבדקו חמישה עולמות זהים של 1,920 צעדים, ללא חקירה או עדכון. השינוי האישי משווה את החדש בסיום האימון לרובוט המקורי בתפקידו. השינוי לאחרים הוא סכום ההפרשים של חמשת השותפים. ההשוואה אינה מול לומד חדש שאינו לומד, ולא מול קבוצה שממשיכה להתאמן בלי החלפה.</p>
<h2>סיכום</h2><p>כל תא כולל 18 התערבויות בתפקידים בשלושה זרעי מקור; אלה אינן 18 קבוצות מקור עצמאיות. הספירה של רווח אישי והפסד לאחרים היא סימן ההפרש, לא מבחן מובהקות ולא הוכחה לניצול מכוון.</p>
<div class="scroll"><table><tr><th>בחירת מקבל</th><th>למידת השותפים</th><th>תועלת לפני</th><th>תועלת אחרי</th><th>החדש מרוויח והאחרים מפסידים</th><th>החדש מפחית עומס לאחרים</th></tr>SUMMARY</table></div>
<img src="changes.png" alt="שינוי בתועלת החדש ובתועלת שותפיו בכל ההרצות">
<h2>התוצאות לפי זרע מקור</h2><p>ממוצע על ששת התפקידים בכל זרע, כדי להראות מה מסתתר מאחורי הממוצע הכללי.</p><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>לפני</th><th>שותפים קפואים וחוקרים</th><th>שותפים לומדים</th></tr>SEEDROWS</table></div><h2>גבולות המסקנה</h2><p>שירות של החדש אינו כשלעצמו הוכחה שהוא משלם מחיר מצטבר עבור אחרים. פעולה זו עולה 0.4 וזמן, אך התועלת העתידית עשויה לכסות זאת. הניסוי מודד הסתגלות ותועלות, לא העדפה אלטרואיסטית פנימית. הלמידה מהוונת תגמולים במקדם 0.99 לכל צעד; המדדים בטבלה מסכמים תגמול ללא היוון על אופק קבוע. לכן שינוי חיובי בטבלה אינו מוכיח שיפור במטרת האימון. גם הבדל בין תנאי הלמידה אינו בהכרח תגובת הדדיות: אין זהות או היסטוריית עזרה בקלט.</p>
<p>העולם מתחיל מחדש לפני אימון ההחלפה; זו אינה החלפה תוך כדי תנועה. שירות עצמי אסור באופן מופשט, מדי עומס גלויים באופן אידיאלי, אין התנגשויות או טיסה. השיטות שונות גם בייצוג ערכי פעולות. נדרשות חזרות נוספות ובקרות על המשך אימון בלי החלפה, זמני נסיעה ומידע כדי להסביר את המנגנון.</p>
<details><summary>כל 72 התוצאות</summary><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>תפקיד</th><th>תנאי</th><th>שינוי אישי</th><th>שינוי לאחרים</th><th>שירותי החדש</th></tr>DETAIL</table></div></details>
<p><a href="protocol.json">פרוטוקול</a> · <a href="summary.json">נתונים</a> · <a href="../directed_stability_v1/index.html">אימון ממושך וערבוב שותפים</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('SUMMARY',''.join(summary)).replace('DETAIL',''.join(detail)).replace('SEEDROWS',''.join(seed_rows)),encoding='utf8')
    for method in ['random','learned']:
        for mode in ['frozen_exploring','adapting']:
            r=[x for x in rows if x['selection']==method and x['mode']==mode]
            print(method,mode,'before',round(np.mean([x['before_return'] for x in r]),1),'after',round(np.mean([x['after_return'] for x in r]),1),'own+/others-',sum(x['own_change']>1e-6 and x['others_change']< -1e-6 for x in r),'serving',sum(x['own_removed']>0 for x in r))


if __name__=='__main__':main()
