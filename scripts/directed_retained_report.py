import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_retained_control_v1')


def main():
    retained=json.loads((ROOT/'summary.json').read_text())
    reset=json.loads(Path('examples/directed_adaptation_v1/summary.json').read_text())
    assert len(retained)==len(reset)==72
    byname={x['name']:x for x in reset};pairs=[]
    for r in retained:
        z=byname[r['name']]
        assert r['before_return']==z['before_return']
        pairs.append(dict(selection=r['selection'],seed=r['seed'],actor=r['actor'],mode=r['mode'],
                          reset=z['after_return'],retained=r['after_return'],source=r['before_return'],
                          difference=z['after_return']-r['after_return'],
                          own_difference=z['own_change']-r['own_change'],others_difference=z['others_change']-r['others_change']))
    (ROOT/'paired.json').write_text(json.dumps(pairs,indent=2))
    table=[];seed_table=[];detail=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,method in zip(axes,['random','learned']):
        for mode,color in [('frozen_exploring','tab:blue'),('adapting','tab:orange')]:
            p=[x for x in pairs if x['selection']==method and x['mode']==mode]
            vals=[np.mean([x[k] for x in p]) for k in ['source','retained','reset']]
            ax.plot(range(3),vals,'o-',color=color,label=mode)
            table.append(f'<tr><td>{method}</td><td>{mode}</td><td>{vals[0]:.1f}</td><td>{vals[1]:.1f}</td><td>{vals[2]:.1f}</td><td>{vals[2]-vals[1]:.1f}</td></tr>')
            print(method,mode,'source/retained/reset',*[round(v,1) for v in vals])
            for seed in [1201,1202,1203]:
                pp=[x for x in p if x['seed']==seed]
                vv=[np.mean([x[k] for x in pp]) for k in ['source','retained','reset']]
                seed_table.append(f'<tr><td>{method}</td><td>{mode}</td><td>{seed}</td><td>{vv[0]:.1f}</td><td>{vv[1]:.1f}</td><td>{vv[2]:.1f}</td><td>{vv[2]-vv[1]:.1f}</td></tr>')
        ax.set_xticks(range(3),['Source','Retained knowledge','Reset focal Q']);ax.set_title(method+' recipient');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Sum of personal returns / 1,920 steps');fig.tight_layout();fig.savefig(ROOT/'control.png',dpi=160);plt.close(fig)
    for x in pairs:detail.append(f"<tr><td>{x['selection']}</td><td>{x['seed']}</td><td>{x['actor']}</td><td>{x['mode']}</td><td>{x['difference']:.1f}</td><td>{x['own_difference']:.1f}</td><td>{x['others_difference']:.1f}</td></tr>")
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>האם הלומד החדש גרם להידרדרות?</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:950px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>האם הלומד החדש גרם להידרדרות?</h1><p>6 בדצמבר 2026 · בקרה מזווגת ל־72 הרצות ההחלפה · ה-goal פעיל.</p>
<p>בניסוי הקודם חלק מהקבוצות הידרדרו לאחר שאיפסנו את הידע של רובוט אחד. ההשוואה למצב שלפני האימון לא הספיקה לייחס זאת להחלפה: גם עצם המשך האימון, העולם החדש וחידוש החקירה עשויים לשנות את הביצועים.</p>
<p><strong>הממצא:</strong> ההידרדרות הופיעה גם כשהידע נשמר. עם שותפים שממשיכים ללמוד ובחירת מקבל אקראית, איפוס דווקא הניב תועלת גבוהה יותר מבקרת שמירת הידע: 2,000 לעומת 1,545. בבחירת מקבל נלמדת הכיוון היה הפוך: 958 לעומת 1,243. אין אפוא השפעה אחידה של כניסת לומד חדש.</p><h2>מה הבקרה משנה?</h2><p>חזרנו על כל 72 ההרצות, אבל שמרנו את פונקציית הערך של הרובוט המסומן. כל היתר נשאר זהה: מדיניות המקור, זרע עולם האימון, זרע מחולל האקראיות, התפקידים שמעדכנים, 30 אלף צעדים, לוח החקירה ועולמות ההערכה. משווים את קבוצת האיפוס לקבוצת שמירת הידע באותו תנאי.</p>
<p>אחרי שהמדיניות יוצרת מסלולים שונים, גם מספר קריאות מחולל האקראיות עשוי להשתנות; זרעים זהים אינם מבטיחים אירועים אקראיים זהים בכל זמן. זו השוואה מזווגת של תנאי האתחול, לא מסלולים פיזיקליים זהים.</p>
<p><strong>גבול חשוב:</strong> בשני התנאים החקירה עולה מחדש ל־0.6 ויורדת ל־0.05. לכן בקרת שמירת הידע אינה המשך רגיל בחקירה הנמוכה של סוף האימון המקורי. אין להסיק ממנה שכל המשך למידה בהכרח מערער את הקבוצה.</p>
<h2>התוצאות</h2><p>מקור = לפני תוספת האימון; שמירת ידע = בלי איפוס; איפוס = רובוט שמתחיל ללמוד מחדש. ההפרש הוא איפוס פחות שמירת ידע, לא איפוס פחות מקור. סכום ההכנסות משמש מדד בלבד; כל רובוט מתאמן על תגמולו האישי בלבד.</p>
<div class="scroll"><table><tr><th>בחירה</th><th>שותפים</th><th>מקור</th><th>שמירת ידע</th><th>איפוס</th><th>הפרש</th></tr>TABLE</table></div><img src="control.png" alt="תועלות מקור, שמירת ידע ואיפוס">
<h2>לפי זרע מקור</h2><p>בכל תא ממוצע על ששת התפקידים/זרעי האימון הנוספים. עדיין יש רק שלושה זרעי מקור לכל שיטה. כאשר כולם מעדכנים ואין איפוס, מספר התפקיד אינו משנה את מסכת הלמידה; הוא מזהה זרע אימון נוסף.</p><div class="scroll"><table><tr><th>בחירה</th><th>שותפים</th><th>זרע</th><th>מקור</th><th>שמירת ידע</th><th>איפוס</th><th>הפרש</th></tr>SEEDS</table></div>
<h2>מה עוד אין כאן?</h2><p>הניסוי מפריד איפוס ידע משאר תנאי האימון, אך לא מפריד בין חידוש חקירה, עולם חדש ואי־יציבות בעדכוני הערך. אין זהות או היסטוריית עזרה בקלט, ולכן ירידה או התאוששות אינן ראיה להדדיות. תועלת מצטברת ללא היוון אינה זהה למטרת האימון עם היוון 0.99. איסור שירות עצמי ומדי עומס אידיאליים נשארים הנחות מופשטות.</p>
<p>הצעד הבא הוא בקרת המשך בחקירה נמוכה, ולא הוספת משקל חברתי כדי לייצב את התוצאה. אחרי בידוד המנגנון נוכל לבחון מה נותנים זיכרון ומידול תגובות השותפים.</p>
<details><summary>כל ההפרשים המזווגים</summary><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>תפקיד</th><th>תנאי</th><th>הפרש קבוצתי</th><th>הפרש אישי</th><th>הפרש לאחרים</th></tr>DETAIL</table></div></details>
<p><a href="paired.json">הפרשים מזווגים</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../directed_adaptation_v1/index.html">ניסוי האיפוס</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)).replace('SEEDS',''.join(seed_table)).replace('DETAIL',''.join(detail)),encoding='utf8')


if __name__=='__main__':main()
