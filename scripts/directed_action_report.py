import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_action_probe_v1')


def main():
    summary=json.loads((ROOT/'summary.json').read_text());assert len(summary)==144
    differences=[];events=[];blocked=0;equivalent=0
    for s in summary:
        r=json.loads((ROOT/f"{s['name']}.json").read_text())
        for c in r['cases']:
            if not c['found']:continue
            blocked+=c['initial']['dirt'][r['actor']]>=6
            equivalent+=all(a['increment']==b['increment'] and a['discounted']==b['discounted'] for a,b in zip(c['arms']['work'],c['arms']['wait']))
            events.append(dict(name=r['name'],world=c['world'],time=c['time'],target=c['target']))
            for d in c['differences']:differences.append(dict(selection=r['selection'],seed=r['seed'],actor=r['actor'],new_high=r['new_high'],partners_high=r['partners_high'],world=c['world'],**d))
    (ROOT/'differences.json').write_text(json.dumps(differences))
    table=[];counts=[];coverage=[]
    for method in ['random','learned']:
        for nh in [False,True]:
            for ph in [False,True]:
                rr=[s for s in summary if s['selection']==method and s['new_high']==nh and s['partners_high']==ph]
                coverage.append(f'<tr><td>{method}</td><td>{int(nh)}</td><td>{int(ph)}</td><td>{sum(s["found"] for s in rr)}/54</td></tr>')
        for alternative in ['work','wait']:
            for horizon in [100,500,1920,3840]:
                r=[x for x in differences if x['selection']==method and x['alternative']==alternative and x['horizon']==horizon]
                for metric in ['increment','discounted']:
                    mutual=sum(x[metric]['own']>1e-6 and x[metric]['others']>1e-6 for x in r)
                    costly=sum(x[metric]['own']< -1e-6 and x[metric]['others']>1e-6 for x in r)
                    row=dict(selection=method,alternative=alternative,horizon=horizon,metric=metric,n=len(r),mutual=mutual,costly=costly)
                    counts.append(row)
                    table.append(f'<tr><td>{method}</td><td>{alternative}</td><td>{horizon}</td><td>{metric}</td><td>{len(r)}</td><td>{mutual}</td><td>{costly}</td></tr>')
    (ROOT/'counts.json').write_text(json.dumps(counts,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,['increment','discounted']):
        for method in ['random','learned']:
            rr=[x[metric] for x in differences if x['selection']==method and x['alternative']=='work' and x['horizon']==3840]
            ax.scatter([x['own'] for x in rr],[x['others'] for x in rr],label=method,alpha=.6,s=18)
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8);ax.set_title(metric+'; service minus work');ax.set_xlabel('Actor return difference');ax.set_ylabel('Other five return difference');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'action_cost.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מה עולה פעולת העזרה?</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:950px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>מה עולה פעולת העזרה, והאם היא מועילה?</h1><p>6 בדצמבר 2026 · בדיקה מאותו מצב התחלתי · ה-goal פעיל.</p>
<p>נבדקו כל 144 המדיניות של ניסוי החקירה, בשלושה עולמות חדשים לכל אחת. חיפשנו את פעולת השירות הראשונה שהרובוט החדש בוחר בעצמו עד 1,920 צעדים. לא בחרנו פעולה לפי תוצאתה, וללא שירות לא כפינו אותו.</p>
<p><strong>מגבלת הדגימה שהתגלתה:</strong> בכל 106 הפעולות הראשונות שנמצאו, המסלול האישי כבר היה חסום. לכן עבודה לא הייתה חלופה יצרנית: היא נחסמה, ונתנה בדיוק אותם תגמולים כמו המתנה בכל האופקים. שתי החלופות אינן שתי ראיות עצמאיות בניסוי הזה. שמונה פעולות אף כוונו למסלול שלא היה עמוס ברגע ההחלטה.</p><h2>מה מושווה?</h2><p>משכפלים את המצב לפני אותה פעולה ואת פעולות שאר הרובוטים. בענף אחד המבצע נותן שירות כמתוכנן; באחר הוא עובד; ובשלישי ממתין צעד אחד. אחר כך כולם חוזרים למדיניות שלמדו, ללא עדכוני למידה. ההמתנה אינה איסור עזרה עתידי: ייתכן שירות כבר בצעד הבא.</p>
<p>כל הענפים מקבלים אותם זרעי בחירה לכל רובוט ולכל זמן יחסי, כדי שדילוג על החלטה בענף אחד לא יזיז את רצף האקראיות של כולם. זו התאמת אקראיות בין הענפים, לא קיבוע פעולותיהם לאחר שהמצב משתנה.</p>
<p>השירות עולה מיד 0.4 וזמן. נמדד הפרש התועלת של המבצע ושל חמשת האחרים לאחר 100, 500, 1,920 ו־3,840 צעדים. increment הוא סכום רגיל; discounted מהוון במקדם 0.99 לכל צעד, כמו באימון. ההיוון מתחיל בנקודת ההתערבות.</p>
<h2>מתי בכלל נמצאה פעולת שירות?</h2><p>0 = חקירה נמוכה באימון; 1 = מחודשת. כל תא כולל 18 מדיניות כפול שלושה עולמות, החולקות שלושה זרעי מקור. FOUND מתוך 432 חיפושים מצאו פעולה. זה אינו מספר חזרות עצמאיות.</p><div class="scroll"><table><tr><th>בחירה</th><th>חקירת החדש באימון</th><th>חקירת השותפים</th><th>נמצאה פעולה</th></tr>COVERAGE</table></div>
<h2>סיווג ההשפעה</h2><p>משתלמת לשני הצדדים = ההפרש למבצע ולאחרים חיובי. תרומה יקרה = המבצע מפסיד והאחרים מרוויחים לעומת החלופה. יתר המקרים אינם מוצגים באחת משתי הקטגוריות האלה, אך נשמרו בנתונים. הסיווג משתמש בסף מספרי 10⁻⁶, לא במבחן מובהקות.</p><img src="action_cost.png" alt="הפרש תועלת בעקבות שירות מול עבודה"><div class="scroll"><table><tr><th>בחירה</th><th>חלופה</th><th>אופק</th><th>מדד</th><th>מקרים</th><th>משתלמת לשני הצדדים</th><th>תרומה יקרה</th></tr>TABLE</table></div>
<p>ב־3,840 צעדים, מול עבודה חסומה/המתנה, נמצאו 34 מתוך 106 מקרים של תועלת חיובית לאחרים ועלות מצטברת למבצע. במדד המהוון נמצאו 35; אין להסיק שמדובר באותם מקרים. רק 7 מקרים הועילו לשני הצדדים בסכום הרגיל ו־10 במדד המהוון.</p><h2>מה מותר להסיק?</h2><p>זו השפעת פעולה בודדת שהמדיניות בחרה, מותנית בכך שנצפתה פעולת שירות. תרומה יקרה אינה מוכיחה מניע אלטרואיסטי: ייתכנו קירוב ערכים לקוי, חוסר התכנסות או פעולה שאינה אופטימלית. רווח למבצע אינו מוכיח שהמדיניות מייצגת במפורש החזרת טובה. האופק וההיוון יכולים לשנות את הסיווג. כאן העבודה וההמתנה נתנו אותם תגמולים משום שהעבודה הייתה חסומה. נדרש לבדוק בנפרד פעולות שירות כאשר משלוח אישי עדיין אפשרי, ולדווח אם המדיניות כלל אינה בוחרת בהן.</p>
<p>השותפים כאן קפואים; אין זו בדיקה של שינוי למידתם בעקבות השירות. אין זו תגובה מיטבית או מבחן יציבות לכל סטייה. שלושה עולמות וזרעי מקור מעטים אינם מספיקים להכללה. אין תגמול חברתי, תכנות הדדיות או בחירת מודל לפי תועלת קבוצתית.</p>
<p><a href="differences.json">כל ההפרשים</a> · <a href="counts.json">הספירות</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('FOUND',str(len(events))).replace('COVERAGE',''.join(coverage)).replace('TABLE',''.join(table)),encoding='utf8')
    assert blocked==len(events)==equivalent
    print('events',len(events),'of',432,'all blocked and work/wait reward-equivalent')
    for row in counts:
        if row['horizon']==3840:print(row)


if __name__=='__main__':main()
