import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_low_exploration_v1')


def main():
    low=json.loads((ROOT/'summary.json').read_text());assert len(low)==72
    high={init:{(x['selection'],x['seed'],x['actor']):x for x in json.loads(Path(f'examples/{folder}/summary.json').read_text()) if x['mode']=='adapting'} for init,folder in [('reset','directed_adaptation_v1'),('retained','directed_retained_control_v1')]}
    pairs=[]
    for x in low:
        h=high[x['initialization']][x['selection'],x['seed'],x['actor']]
        assert h['before_return']==x['before_return']
        pairs.append(dict(selection=x['selection'],seed=x['seed'],actor=x['actor'],initialization=x['initialization'],source=x['before_return'],low=x['after_return'],restart=h['after_return'],difference=x['after_return']-h['after_return'],own_difference=x['own_change']-h['own_change'],others_difference=x['others_change']-h['others_change']))
    (ROOT/'paired.json').write_text(json.dumps(pairs,indent=2))
    table=[];seeds=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,method in zip(axes,['random','learned']):
        for init,color in [('retained','tab:blue'),('reset','tab:orange')]:
            p=[x for x in pairs if x['selection']==method and x['initialization']==init]
            v=[np.mean([x[k] for x in p]) for k in ['source','restart','low']]
            ax.plot(range(3),v,'o-',color=color,label=init)
            table.append(f'<tr><td>{method}</td><td>{init}</td><td>{v[0]:.1f}</td><td>{v[1]:.1f}</td><td>{v[2]:.1f}</td><td>{v[2]-v[1]:.1f}</td></tr>')
            print(method,init,'source/restart/low',*[round(z,1) for z in v])
            for seed in [1201,1202,1203]:
                pp=[x for x in p if x['seed']==seed];vv=[np.mean([x[k] for x in pp]) for k in ['restart','low']]
                seeds.append(f'<tr><td>{method}</td><td>{init}</td><td>{seed}</td><td>{vv[0]:.1f}</td><td>{vv[1]:.1f}</td><td>{vv[1]-vv[0]:.1f}</td></tr>')
        ax.set_title(method+' recipient');ax.set_xticks(range(3),['Source','Restart exploration','Constant 5%']);ax.legend();ax.grid(alpha=.2)
    axes[0].set_ylabel('Sum of personal returns / 1,920 steps');fig.tight_layout();fig.savefig(ROOT/'exploration.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מה עושה חידוש החקירה?</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:900px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>האם חידוש החקירה מערער את העזרה?</h1><p>6 בדצמבר 2026 · בקרה על לוח החקירה · ה-goal פעיל.</p>
<p>בניסויי ההחלפה הקודמים החקירה הועלתה מחדש ל־60% אצל כל הרובוטים, ואז ירדה ל־5%. כדי לבודד זאת, הרצנו 72 הרצות נוספות עם חקירה קבועה של 5%. כולן משתמשות בתגמול אישי בלבד.</p>
<p><strong>הממצא:</strong> חקירה קבועה של 5% לא פתרה את חוסר היציבות. בבחירה אקראית היא שיפרה את ממוצע שמירת הידע מ־1,545 ל־1,851, אבל הורידה את ממוצע איפוס הרובוט מ־2,000 ל־1,751. בבחירה נלמדת שני הממוצעים ירדו מעט. אין יתרון אחיד ללוח החקירה הנמוך.</p><h2>תכנון הבדיקה</h2><p>כל ששת הרובוטים ממשיכים לעדכן את פונקציית הערך. בדקנו גם שמירת ידע אצל כולם (retained) וגם איפוס רובוט אחד (reset). אותו זרע מקור, תפקיד מסומן, עולם אימון, זרע אקראיות, משך של 30 אלף צעדים ועולמות הערכה משמשים בכל זוג. מול ההרצה הקודמת משתנה רק לוח החקירה.</p>
<p>העולם עדיין מתחיל מחדש: זו בקרה על החקירה, לא המשך של אותו מצב פיזיקלי. לאחר שמסלולי הפעולה שונים, זרעים זהים אינם מבטיחים אותם אירועים בכל צעד. שלושת זרעי המקור לכל שיטה נשארים יחידות עצמאיות מעטות; ששת התפקידים אינם שישה אימוני מקור נוספים.</p>
<h2>תועלת לפני ואחרי</h2><div class="scroll"><table><tr><th>בחירה</th><th>ידע</th><th>מקור</th><th>חקירה מחודשת</th><th>חקירה קבועה 5%</th><th>קבועה פחות מחודשת</th></tr>TABLE</table></div><img src="exploration.png" alt="השוואת לוחות חקירה עם ובלי איפוס ידע">
<h2>לפי זרע מקור</h2><div class="scroll"><table><tr><th>בחירה</th><th>ידע</th><th>זרע</th><th>מחודשת</th><th>קבועה</th><th>הפרש</th></tr>SEEDS</table></div>
<h2>מה אפשר לפרש?</h2><p>הבדל מזווג בין לוחות החקירה מעיד על השפעתם בתנאים שנבדקו. הוא אינו מבדיל בין הפרעה לפעילות המשימה במהלך האימון לבין שינוי בפונקציות הערך. מדידת הביצועים נעשית אחרי האימון ללא חקירה, כך שההפרש אינו רק עלות ישירה של פעולות אקראיות בזמן ההערכה.</p>
<p>חקירה נמוכה עלולה גם למנוע מלומד חדש לגלות עזרה מועילה. לכן אין לבחור אותה רק לפי רווח קבוצתי, ואין להציג הצלחה בלוח מסוים כהוכחה לאלטרואיזם או להתכנסות. סכום התגמולים מוצג לצורך ניתוח; מטרת כל רובוט היא ההכנסה האישית שלו עם היוון 0.99.</p>
<p>נותרו בדיקות של זרעי מקור נוספים, עלות מצטברת של עזרה, מידע וזיכרון, והשוואת תועלת מהוונת למטרת האימון. אילוץ שירות עצמי, מידע אידיאלי והיעדר פיזיקת תיקון/טיסה נשארים מגבלות. אין שאלת תזה נבחרת או טענת מקוריות.</p>
<p><a href="paired.json">כל ההפרשים</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../directed_retained_control_v1/index.html">בקרת שמירת הידע</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)).replace('SEEDS',''.join(seeds)),encoding='utf8')


if __name__=='__main__':main()
