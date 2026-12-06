import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_asymmetric_v1')


def main():
    mixed=json.loads((ROOT/'summary.json').read_text());assert len(mixed)==72
    high=json.loads(Path('examples/directed_adaptation_v1/summary.json').read_text())
    low=json.loads(Path('examples/directed_low_exploration_v1/summary.json').read_text())
    allrows=[]
    for row in mixed:allrows.append(dict(row,new_high=row['schedule']=='new_high',partners_high=row['schedule']=='partners_high'))
    for row in high:
        if row['mode']=='adapting':allrows.append(dict(row,new_high=True,partners_high=True))
    for row in low:
        if row['initialization']=='reset':allrows.append(dict(row,new_high=False,partners_high=False))
    assert len(allrows)==144
    (ROOT/'factorial.json').write_text(json.dumps(allrows,indent=2))
    table=[];seeds=[];effects=[]
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,method in zip(axes,['random','learned']):
        grid=np.zeros((2,2))
        for nh in [False,True]:
            for ph in [False,True]:
                r=[x for x in allrows if x['selection']==method and x['new_high']==nh and x['partners_high']==ph]
                mean=np.mean([x['after_return'] for x in r]);grid[int(nh),int(ph)]=mean
                helping=sum(x['own_removed']>0 for x in r)
                table.append(f"<tr><td>{method}</td><td>{'מחודשת' if nh else 'נמוכה'}</td><td>{'מחודשת' if ph else 'נמוכה'}</td><td>{mean:.1f}</td><td>{helping}/18</td><td>{np.mean([x['own_change'] for x in r]):.1f}</td></tr>")
                for seed in [1201,1202,1203]:
                    rr=[x for x in r if x['seed']==seed]
                    seeds.append(f"<tr><td>{method}</td><td>{seed}</td><td>{int(nh)}</td><td>{int(ph)}</td><td>{np.mean([x['after_return'] for x in rr]):.1f}</td></tr>")
                print(method,nh,ph,round(mean,1),'helping',helping)
        ax.imshow(grid,vmin=0,vmax=2500,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{grid[i,j]:.0f}',ha='center',va='center',color='white' if grid[i,j]>1500 else 'black',fontsize=15)
        ax.set_xticks([0,1],['5%','Restart']);ax.set_yticks([0,1],['5%','Restart']);ax.set_xlabel('Experienced partners');ax.set_ylabel('Newcomer');ax.set_title(method+' recipient')
        effects.append(dict(selection=method,newcomer_effect_partners_low=float(grid[1,0]-grid[0,0]),newcomer_effect_partners_restart=float(grid[1,1]-grid[0,1]),interaction=float(grid[1,1]-grid[1,0]-grid[0,1]+grid[0,0])))
    fig.tight_layout();fig.savefig(ROOT/'factorial.png',dpi=160);plt.close(fig)
    (ROOT/'effects.json').write_text(json.dumps(effects,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מי צריך לחקור?</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:900px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>מי צריך לחקור — החדש או השותפים?</h1><p>6 בדצמבר 2026 · השוואה פקטוריאלית · ה-goal פעיל.</p>
<p>השלמנו את ארבעת צירופי החקירה, עם רובוט אחד שמתחיל ללמוד מחדש וחמישה שותפים בעלי ניסיון. כולם ממשיכים ללמוד. חקירה נמוכה היא 5% קבועים; מחודשת מתחילה ב־60% ויורדת ל־5%. אלה הסתברויות בחירת פעולה אקראית, לא משקל חברתי.</p>
<p><strong>הממצא המרכזי:</strong> הופעת עזרה וביצועי הקבוצה אינם אותו מדד. בבחירת מקבל אקראית, החדש עזר ב־0 מתוך 18 הרצות כשכולם חקרו מעט, ב־6 כשחקירת החדש חודשה, ב־3 כשרק השותפים חידשו חקירה, וב־14 כשכולם חידשו חקירה. אלה ספירות תיאוריות בשלושה זרעי מקור, לא 18 ניסויים עצמאיים.</p><p>בבחירת מקבל נלמדת, חקירה מחודשת של החדש בלבד נתנה תועלת קבוצתית ממוצעת גבוהה יותר מחידוש אצל כולם — 1,412 לעומת 958 — אבל פחות חדשים עזרו: 3 לעומת 8. לכן בחירת התנאי לפי הצלחה קבוצתית בלבד עלולה להציג ניצול של תרומות השותפים כהצלחה בלמידת עזרה; עדיין נדרש ניסוי נגד־עובדתי כדי לקבוע ניצול.</p><h2>מה קבוע?</h2><p>אותו עולם רובוטי מתמשך, שישה רובוטים, תגמול אישי בלבד, מסלול שירות של אחר ואיסור שירות עצמי. אותו זרע מקור, תפקיד, זרע עולם האימון, משך 30 אלף צעדים וחמשת עולמות ההערכה. כל נקודת השוואה משלבת את שלושת זרעי המקור ואת ששת התפקידים. 72 הרצות חדשות משלימות 72 קיימות; הן אינן 144 זרעי מקור עצמאיים.</p>
<h2>התוצאות</h2><img src="factorial.png" alt="תועלת בכל ארבעת צירופי החקירה"><div class="scroll"><table><tr><th>בחירת מקבל</th><th>חקירת החדש</th><th>חקירת השותפים</th><th>סכום תועלות</th><th>חדש שביצע שירות מועיל</th><th>שינוי בתועלת החדש מול המקור</th></tr>TABLE</table></div>
<p>עמודת השירות סופרת מקרים שבהם החדש הפחית בפועל עומס ממסלול אחר, ולא רק התחיל פעולת שירות. כל שירות עולה לו זמן ו־0.4, אבל אין בכך הוכחה להפסד מצטבר: ייתכן שהתרומה משתלמת לאורך זמן. השינוי האישי משווה לרובוט המקורי המאומן, ולא לחלופה של אי־עזרה.</p>
<h2>אין בחירת מדיניות לפי הצלחה קבוצתית</h2><p>כל הצירופים מוצגים. ההשוואה נועדה לאבחן מתי הלמידה מגלה ושומרת על שירות לאחרים; היא אינה מכניסה תגמול קבוצתי ואינה בוחרת את המודל בעל הציון הקבוצתי הגבוה כראיה להופעה עצמאית.</p>
<h2>לפי זרע מקור</h2><p>0 = חקירה נמוכה; 1 = מחודשת. כל שורה ממוצעת על ששת התפקידים. אין כאן מבחן מובהקות או הכללה לאוכלוסיית משימות.</p><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>חדש</th><th>שותפים</th><th>תועלת</th></tr>SEEDS</table></div>
<h2>גבולות והמשך</h2><p>העולם מתאפס לפני אימון ההחלפה, אך נשאר מתמשך במהלכו. זרעים זהים אינם מסנכרנים אירועים לאחר שהתנהגויות שונות משנות את המסלול. הקלט עדיין אינו כולל זהות או היסטוריית עזרה; אין לפרש תוצאות כהחזרת טובה. מדדי ההכנסה כאן אינם מהוונים, בעוד הלמידה משתמשת בהיוון 0.99.</p>
<p>לפני הרחבת טענות על אלטרואיזם נדרשים זרעי מקור חדשים, בדיקת עלות ותועלת של פעולת עזרה ביחס לחלופה, ובקרת מידע וזיכרון. הצורך הפיזי בשירות חיצוני והמידע האידיאלי עדיין דורשים הצדקה מציאותית. לא נבחרה שאלת תזה.</p>
<p><a href="factorial.json">כל הנתונים המשולבים</a> · <a href="effects.json">הפרשי לוחות חקירה</a> · <a href="protocol.json">פרוטוקול ההרצות החדשות</a> · <a href="../private_reward_index.html">מפת החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)).replace('SEEDS',''.join(seeds)),encoding='utf8')


if __name__=='__main__':main()
