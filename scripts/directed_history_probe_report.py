import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_history_probe_v1')


def main():
    summary=json.loads((ROOT/'summary.json').read_text());assert len(summary)==50
    means=[];coverage=[]
    for row in summary:
        d=json.loads((ROOT/f"{row['name']}.json").read_text())
        for c in d['cases']:
            for alternative in ['work','wait']:
                for horizon in [100,500,1920,3840]:
                    differences=[next(x for x in r['differences'] if x['alternative']==alternative and x['horizon']==horizon) for r in c['runs']]
                    for metric in ['increment','discounted']:
                        own=[x[metric]['own'] for x in differences];others=[x[metric]['others'] for x in differences]
                        means.append(dict(selection=d['selection'],seed=d['seed'],world=d['world'],actor=c['actor'],time=c['time'],context=c['context'],margin=c['margin'],alternative=alternative,horizon=horizon,metric=metric,own=float(np.mean(own)),others=float(np.mean(others)),own_min=min(own),own_max=max(own),others_min=min(others),others_max=max(others),all_costly=all(a< -1e-6 and b>1e-6 for a,b in zip(own,others)),all_mutual=all(a>1e-6 and b>1e-6 for a,b in zip(own,others))))
    (ROOT/'case_means.json').write_text(json.dumps(means))
    table=[];counts=[]
    for method in ['random','learned']:
        for seed in range(1301,1306):coverage.append(f'<tr><td>{method}</td><td>{seed}</td><td>{sum(r["events"] for r in summary if r["selection"]==method and r["seed"]==seed)}/30</td></tr>')
        for alternative in ['work','wait']:
            for horizon in [100,500,1920,3840]:
                for metric in ['increment','discounted']:
                    r=[x for x in means if x['selection']==method and x['alternative']==alternative and x['horizon']==horizon and x['metric']==metric]
                    mutual=sum(x['own']>1e-6 and x['others']>1e-6 for x in r);costly=sum(x['own']< -1e-6 and x['others']>1e-6 for x in r)
                    row=dict(selection=method,alternative=alternative,horizon=horizon,metric=metric,n=len(r),mutual=mutual,costly=costly,all_mutual=sum(x['all_mutual'] for x in r),all_costly=sum(x['all_costly'] for x in r))
                    counts.append(row)
                    table.append(f'<tr><td>{method}</td><td>{alternative}</td><td>{horizon}</td><td>{metric}</td><td>{len(r)}</td><td>{mutual}</td><td>{costly}</td><td>{row["all_costly"]}</td></tr>')
    (ROOT/'counts.json').write_text(json.dumps(counts,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,['increment','discounted']):
        for method in ['random','learned']:
            r=[x for x in means if x['selection']==method and x['alternative']=='work' and x['horizon']==3840 and x['metric']==metric]
            ax.scatter([x['own'] for x in r],[x['others'] for x in r],label=method,alpha=.7,s=22)
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8);ax.set_title(metric+'; mean of 3 continuations');ax.set_xlabel('Own return: service minus work');ax.set_ylabel('Other five return difference');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'memory_action.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה מול עבודה זמינה</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1050px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>הפעם העבודה אפשרית: מי מרוויח מהשירות?</h1><p>6 בדצמבר 2026 · בדיקה המשמרת את הזיכרון · ה-goal פעיל.</p>
<p>כל עשרת המודלים עם הזיכרון לאחר 120 אלף צעדים נבדקו בחמישה עולמות חדשים. לכל רובוט חיפשנו עד 3,840 צעדים את השירות הראשון שנבחר כשעבודה אישית אפשרית וכשערך השירות גבוה מעבודה ומהמתנה. לא נבחרו מצבים לפי התוצאה העתידית. נמצאו EVENTS מצבים מתוך 300 חיפושי רובוט־עולם.</p>
<p><strong>הממצא:</strong> מול עבודה, באופק 3,840 צעדים, 23 מתוך 59 המצבים הראו בממוצע משלושת ההמשכים תועלת חיובית לאחרים ועלות למבצע; ב־10 הכיוון נשמר בכל שלושת ההמשכים. במדד המהוון המספרים הם 43 ו־24, בהתאמה. 10 מצבים הועילו לשני הצדדים בממוצע בסכום הרגיל, אך אף אחד מהם לא שמר על שני הסימנים בכל שלושת ההמשכים.</p><h2>מה נשמר בהשוואה?</h2><p>העולם הפיזיקלי והזיכרון של כל הרובוטים משוכפלים לפני ההחלטה. משווים שירות, עבודה והמתנה. אחרי הפעולה הזיכרון מתעד את הפעולה שבאמת בוצעה בכל ענף, וכולם ממשיכים במדיניות הקפואה. העבודה חלופה אפשרית הפעם, ולא ניסיון חסום.</p>
<p>לכל מצב נבדקו שלושה המשכים אקראיים עם התאמה בין הענפים לפי רובוט וזמן. המספרים בטבלה מסווגים את ממוצע ההפרש משלושת ההמשכים; הטור האחרון דורש תרומה יקרה בכל שלושתם. שלושה המשכים אינם רווח סמך, ומצבים החולקים מדיניות או זרע מקור אינם עצמאיים.</p>
<p><a href="replay_comparison/index.html">סרטון: שירות ועבודה מאותו מצב, זה לצד זה</a>. מוצג המקרה הראשון לפי סדר שנקבע מראש, לא מקרה שנבחר לפי הצלחה.</p>
<h2>היכן נמצאו מצבים מתאימים?</h2><div class="scroll"><table><tr><th>בחירה</th><th>זרע מקור</th><th>מצבים מתאימים מתוך 30</th></tr>COVERAGE</table></div>
<h2>עלות למבצע ותועלת לאחרים</h2><img src="memory_action.png" alt="הפרש תועלת לשירות מול עבודה כששתיהן אפשריות"><p>משתלמת לשני הצדדים: הפרש חיובי למבצע ולאחרים. תרומה יקרה: הפסד למבצע ורווח לאחרים. אלה סימנים עם סף מספרי 10⁻⁶, לא מבחני מובהקות. יתר המצבים אינם בשתי הקטגוריות האלה. increment הוא סכום רגיל; discounted מהוון ב־0.99 החל מההתערבות.</p><div class="scroll"><table><tr><th>בחירה</th><th>חלופה</th><th>אופק</th><th>מדד</th><th>מצבים</th><th>משתלמת לשניהם, בממוצע</th><th>תרומה יקרה, בממוצע</th><th>תרומה יקרה בכל 3 ההמשכים</th></tr>TABLE</table></div>
<h2>זו התנהגות, לא הוכחת מניע</h2><p>גם אם שירות עולה למבצע לאורך זמן, זו יכולה להיות תוצאה של אומדן ערך לא מדויק או מדיניות שלא התכנסה. העדפת Q חיובית מול הפסד בפועל אינה לבדה הוכחת כיול לקוי: הערך מתייחס למצבים שמקודדים באותם מאפיינים, ובבחירה אקראית גם לממוצע מקבלים, בעוד ההתערבות מקבעת מקבל מסוים.</p>
<p>אין כאן למידה של השותפים בעקבות הפעולה, תגובה מיטבית או יציבות מול כל סטייה. הזיכרון אינו מכיל זהות או יומן עזרה של שותפים. אין תגמול חברתי או בחירת מודל לפי הכנסה קבוצתית. צריך להפריד תרומה יקרה, הדדיות משתלמת והעדפה אלטרואיסטית פנימית.</p>
<p><a href="case_means.json">כל ממוצעי המצבים וטווחי ההמשכים</a> · <a href="counts.json">ספירות</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('EVENTS',str(sum(r['events'] for r in summary))).replace('COVERAGE',''.join(coverage)).replace('TABLE',''.join(table)),encoding='utf8')
    print('events',sum(r['events'] for r in summary))
    for r in counts:
        if r['horizon']==3840:print(r)


if __name__=='__main__':main()
