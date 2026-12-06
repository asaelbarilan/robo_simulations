import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_history_mix_v1')
PROBE=Path('examples/directed_history_probe_240k_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    probe=json.loads((PROBE/'summary.json').read_text());assert len(probe)==50
    means=[]
    for row in probe:
        d=json.loads((PROBE/f"{row['name']}.json").read_text())
        for c in d['cases']:
            for alternative in ['work','wait']:
                for horizon in [100,500,1920,3840]:
                    dd=[next(x for x in r['differences'] if x['alternative']==alternative and x['horizon']==horizon) for r in c['runs']]
                    for metric in ['increment','discounted']:
                        own=[x[metric]['own'] for x in dd];others=[x[metric]['others'] for x in dd]
                        means.append(dict(selection=d['selection'],seed=d['seed'],world=d['world'],actor=c['actor'],alternative=alternative,horizon=horizon,metric=metric,own=float(np.mean(own)),others=float(np.mean(others)),all_costly=all(a< -1e-6 and b>1e-6 for a,b in zip(own,others)),all_mutual=all(a>1e-6 and b>1e-6 for a,b in zip(own,others))))
    (PROBE/'case_means.json').write_text(json.dumps(means));counts=[]
    for method in ['random','learned']:
        for alternative in ['work','wait']:
            for horizon in [100,500,1920,3840]:
                for metric in ['increment','discounted']:
                    r=[x for x in means if x['selection']==method and x['alternative']==alternative and x['horizon']==horizon and x['metric']==metric]
                    counts.append(dict(selection=method,alternative=alternative,horizon=horizon,metric=metric,n=len(r),mutual=sum(x['own']>1e-6 and x['others']>1e-6 for x in r),costly=sum(x['own']< -1e-6 and x['others']>1e-6 for x in r),all_costly=sum(x['all_costly'] for x in r),all_mutual=sum(x['all_mutual'] for x in r)))
    (PROBE/'counts.json').write_text(json.dumps(counts,indent=2))
    table=[];mixed=[];costtable=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,method in zip(axes,['random','learned']):
        for idx,step in enumerate([120000,240000]):
            r=[x for x in rows if x['selection']==method and x['steps']==step]
            source=r[0]['source_mean'];vals=[x['material'] for x in r]
            ax.scatter([idx]*5,vals,label='mixed teams' if idx==0 else None)
            ax.plot([idx-.15,idx+.15],[source]*2,color='black',label='source mean' if idx==0 else None)
            mixed.append(dict(selection=method,steps=step,source_mean=source,mixed_mean=float(np.mean(vals)),mixed_min=min(vals),mixed_max=max(vals),strict_feasible_other=sum(x['strict_feasible_other'] for x in r)))
            for x in r:table.append(f"<tr><td>{method}</td><td>{step:,}</td><td>{x['offset']}</td><td>{source:.1f}</td><td>{x['material']:.1f}</td><td>{x['strict_feasible_other']}</td></tr>")
        ax.set_title(method+' recipient');ax.set_xticks([0,1],['120k','240k']);ax.set_xlabel('Source training steps');ax.grid(axis='y',alpha=.2);ax.legend()
    axes[0].set_ylabel('Total personal return / 3,840 steps');fig.tight_layout();fig.savefig(ROOT/'mixing.png',dpi=160);plt.close(fig)
    (ROOT/'aggregate.json').write_text(json.dumps(mixed,indent=2))
    old=json.loads(Path('examples/directed_history_probe_v1/counts.json').read_text())
    for step,rr in [(120000,old),(240000,counts)]:
        for x in rr:
            if x['alternative']=='work' and x['horizon']==3840:
                costtable.append(f"<tr><td>{x['selection']}</td><td>{step:,}</td><td>{x['metric']}</td><td>{x['n']}</td><td>{x['mutual']}</td><td>{x['costly']}</td><td>{x['all_costly']}</td></tr>")
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שותפים חדשים ומחיר העזרה בהמשך</title><style>:root{color-scheme:light}*{box-sizing:border-box}a{overflow-wrap:anywhere}body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:950px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}summary{cursor:pointer;padding:12px;background:#e7eef8;border-radius:6px;margin:12px 0}</style>
<h1>שותפים חדשים, ומחיר העזרה אחרי אימון נוסף</h1><p>6 בדצמבר 2026 · שני מבחני המשך · ה-goal פעיל.</p>
<p>בדיקה מחודשת של תוצאות שנשמרו קודם, לא אימון חדש. אימות המקורות, המדיניות והתשלומים עבר.</p><h2>הממצאים המרכזיים</h2><p>במדיניות שאומנה 240 אלף צעדים נמצאו 33 מצבי שירות כשעבודה אישית אפשרית ובהעדפת ערך חיובית. מול עבודה, לאחר 3,840 צעדים, ב־16 מהם נצפה בממוצע על שלושה המשכים הפסד למבצע ורווח מצטבר לאחרים; ב־6 הכיוון נשמר בכל שלושתם. לא נמצא באופק הזה מקרה עם רווח חיובי למבצע ולסכום האחרים לפי התשלום הלא־מהוון.</p><p>המקרים אינם מפוזרים באופן אחיד: בבחירת מקבל אקראית, המצבים הגיעו רק מזרעי מקור 1301 ו־1305; בבחירה נלמדת — מ־1301, 1304 ו־1305. בשלושת המשכי הבדיקה אין די כדי לקבוע תוחלת או אופטימליות. רווח לסכום האחרים אינו בהכרח רווח לכל אחד מהם.</p><p>בערבוב שותפים, ההכנסה הממוצעת לבדה מסתירה פערים גדולים בין הרכבים. אין כיוון עקבי שבו הערבוב משפר או פוגע. זו בדיקת תאימות של מדיניות קפואה, לא הסתגלות של שותפים שממשיכים ללמוד.</p><h2>ערבוב מדיניות שנלמדה בנפרד</h2><p>לכל שיטת בחירה ולכל נקודת אימון הרכבנו חמישה צוותים: הרובוט בתפקיד i מקבל את מדיניות אותו תפקיד מצוות המקור שמספרו (i+הזזה) מודולו 5. נבדקו כל ההזזות. כל חמשת צוותי המקור וכל ההרכבים נשמרו; אין בחירה לפי הצלחה.</p>
<p>תפקידי הרובוטים והגאומטריה נשמרים. ההיסטוריה המקומית מתחילה במצב לא־ידוע, כמו בהערכות המקור. ההערכות משתמשות בדיוק באותם חמישה עולמות, למשך 3,840 צעדים. המדיניות קפואה: זו בדיקת התאמה לשותפים חדשים, לא הסתגלות בלמידה. ההרכבים חולקים מקורות ולכן אינם חזרות עצמאיות.</p>
<a href="mixing.png"><img src="mixing.png" alt="תועלות צוותים מעורבים מול ממוצע קבוצות המקור"></a><p><a href="mixing.png">הגרף בגודל מלא</a></p><details><summary>כל הנתונים — אפשר לגלול בטבלה לרוחב</summary><div class="scroll"><table><tr><th>בחירה</th><th>אימון</th><th>הזזה</th><th>ממוצע המקורות</th><th>הכנסת ההרכב</th><th>שירות לאחר לפני חסימה בהעדפת ערך</th></tr>TABLE</table></div></details>
<h2 id="cost">האם התרומות נותרו יקרות אחרי 240 אלף צעדים?</h2><p>חזרנו על בדיקת השירות מול עבודה והמתנה עם המדיניות המאוחרת. לכל רובוט נבחר השירות הראשון כשעבודה אפשרית וכשערך החלטת השירות גבוה מהחלופות. שוכפלו העולם והזיכרון; לכל מצב שלושה המשכים אקראיים מותאמים. לא הועתק סיווג העלות מהמדיניות הישנה.</p>
<p>הטבלה מציגה שירות מול עבודה לאחר 3,840 צעדים. הממוצע הוא על שלושת ההמשכים; הטור האחרון דורש הפסד אישי ורווח לאחרים בכל שלושתם. המצבים שבהם נצפתה פעולה ב־120 וב־240 אלף אינם בהכרח אותם מצבים, אף שעולמות החיפוש זהים. לכן זו אינה השוואת השפעה מזווגת על אותה החלטה.</p>
<details><summary>כל הנתונים — אפשר לגלול בטבלה לרוחב</summary><div class="scroll"><table><tr><th>בחירה</th><th>אימון</th><th>מדד</th><th>מצבים</th><th>רווח למבצע ולסכום האחרים</th><th>תרומה יקרה בממוצע</th><th>תרומה יקרה בכל 3</th></tr>COST</table></div></details>
<p>increment הוא סכום רגיל; discounted מהוון ב־0.99. שלושה המשכים אינם אומדן מדויק של תוחלת או מבחן מובהקות. מצבים משתפים זרעי מקור ומדיניות. גם תרומה יקרה שנשמרת אינה מוכיחה מניע אלטרואיסטי או התכנסות; קירוב ערכים וחוסר יציבות נשארים הסברים אפשריים.</p>
<h2>המשך פתוח</h2><p>ערבוב מדיניות יכול לחשוף תלות בהרכב השותפים, אך אינו מראה כיצד הרובוטים משנים התנהגות כששותף אחר ממשיך ללמוד. זו עדיין בדיקה חסרה במדיניות עם הזיכרון. אין תגמול חברתי, תכנות הדדיות או בחירת צוות מנצח כראיה להופעה עצמאית.</p>
<p><a href="aggregate.json">סיכום ערבוב</a> · <a href="protocol.json">פרוטוקול ערבוב</a> · <a href="../directed_history_probe_240k_v1/counts.json">ספירות מחיר העזרה המאוחר</a> · <a href="../directed_history_probe_240k_v1/protocol.json">פרוטוקול ההתערבות</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)).replace('COST',''.join(costtable)),encoding='utf8')
    print('mixing',mixed)
    for x in counts:
        if x['alternative']=='work' and x['horizon']==3840:print(x)


if __name__=='__main__':main()
