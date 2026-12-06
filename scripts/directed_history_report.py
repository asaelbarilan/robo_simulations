import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_history_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());assert len(rows)==20
    table=[];aggregate=[];value_rows=[]
    audited=json.loads((ROOT/'action_values.json').read_text())
    value_counts=[]
    for method in ['random','learned']:
        for steps in [30000,120000]:
            events=[e for r in audited if r['selection']==method and r['history'] for c in r['cases'] if c['steps']==steps for e in c['events']]
            strict=sum(e['strict_service_preference'] for e in events);zero=sum(e['all_values_zero'] for e in events);initial=sum(e['context']==10 for e in events)
            value_counts.append(dict(selection=method,steps=steps,events=len(events),strict=strict,all_zero=zero,initial_context=initial))
            value_rows.append(f'<tr><td>{method}</td><td>{steps:,}</td><td>{len(events)}</td><td>{strict}</td><td>{zero}</td><td>{initial}</td></tr>')
    (ROOT/'value_counts.json').write_text(json.dumps(value_counts,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,method in zip(axes,['random','learned']):
        for history,color in [(False,'tab:blue'),(True,'tab:orange')]:
            group=[x for x in rows if x['selection']==method and x['history']==history]
            points=[]
            for row in group:
                cp=row['checkpoints'];v=[x['material'] for x in cp];points.append(v)
                ax.plot([30,120],v,color=color,alpha=.25)
                table.append(f"<tr><td>{method}</td><td>{row['seed']}</td><td>{'כן' if history else 'לא'}</td><td>{v[0]:.1f}</td><td>{v[1]:.1f}</td><td>{cp[0]['feasible_services']}</td><td>{cp[1]['feasible_services']}</td></tr>")
            ax.plot([30,120],np.mean(points,axis=0),'o-',color=color,label='history' if history else 'no history')
            for steps in [30000,120000]:
                cp=[next(x for x in r['checkpoints'] if x['steps']==steps) for r in group]
                a=dict(selection=method,history=history,steps=steps,mean_material=float(np.mean([x['material'] for x in cp])),services=sum(x['services'] for x in cp),feasible_services=sum(x['feasible_services'] for x in cp),seeds_with_feasible_service=sum(x['feasible_services']>0 for x in cp))
                aggregate.append(a);print(a)
        ax.set_title(method+' recipient');ax.set_xlabel('Training steps (thousands)');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Total personal return / 3,840 steps');fig.tight_layout();fig.savefig(ROOT/'history.png',dpi=160);plt.close(fig)
    (ROOT/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>זיכרון מקומי וזרעים חדשים</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1000px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>האם זיכרון מקומי משנה מתי נלמדת עזרה?</h1><p>6 בדצמבר 2026 · חמישה זרעי מקור חדשים · ה-goal פעיל.</p>
<p>בניסויים הקודמים נצפה שירות לאחרים רק כשהעבודה האישית חסומה. כאן נבדקה אפשרות שהלומד מוגבל בגלל המידע שהוא שומר: הוספנו זיכרון של סוג הפעולה האישית האחרונה וכיוון השינוי בעומס האישי מאז אותה החלטה.</p>
<p><strong>ממצא ראשוני:</strong> ללא זיכרון לא נצפה שירות כשהעבודה האישית אפשרית. עם הזיכרון, אחרי 120 אלף צעדים נצפו 363 פעולות כאלה: 187 עם העדפת ערך ממשית לשירות ו־176 כשכל ערכי הפעולה היו אפס. במקביל, ההכנסה הממוצעת עם זיכרון הייתה נמוכה יותר בשתי שיטות בחירת המקבל.</p><p>העדפה ממשית הופיעה ב־3 מתוך 5 זרעים בבחירה אקראית וב־4 מתוך 5 בבחירה נלמדת, אך 154 מתוך 187 הפעולות הגיעו מזרע 1305 בשתי השיטות. לכן אין להתייחס למאות הפעולות כאל מאות חזרות עצמאיות.</p><h2>מה השתנה ומה נשאר?</h2><p>20 אימונים חדשים: חמישה זרעים, שתי שיטות בחירת מקבל ושני תנאי זיכרון. שישה רובוטים, עולם מתמשך ללא איפוס בין משלוחים, 120 אלף צעדי אימון, אותו תגמול אישי ואותו לוח חקירה. נבדקים מראש שני checkpoints — 30 ו־120 אלף — בלי לבחור לפי הצלחה קבוצתית.</p>
<p>הזיכרון כולל עבודה/המתנה/שירות/לא־ידוע וכיוון שינוי עומס שלילי/אפס/חיובי: 12 מצבים. הוא אינו כולל זהות שותף, מי עזר, תגמולים של אחרים או הודעות. מדי העומס של המועמדים נשארים אידיאליים בשני התנאים. טבלת הערכים גדלה פי 12, ולכן הבדיקה אינה מפרידה מידע מועיל מקיבולת ומקושי דגימה.</p>
<p>הקוד ללא זיכרון נבדק כזהה ללומד הקודם באותו לוח חקירה. כל מדיניות הוערכה בחמישה עולמות חדשים במשך 3,840 צעדים, עם ספירת כל החלטות השירות. חמישה עולמות הערכה אינם חמישה זרעי אימון נוספים.</p>
<h2>תוצאות כל הזרעים</h2><img src="history.png" alt="תוצאות עם ובלי זיכרון בחמישה זרעים"><p>קווים דקים הם זרעי אימון, וקווים עבים ממוצעים. ההכנסה משמשת מדד בלבד, לא תגמול חברתי.</p><div class="scroll"><table><tr><th>בחירה</th><th>זרע</th><th>זיכרון</th><th>הכנסה ב־30 אלף</th><th>הכנסה ב־120 אלף</th><th>שירות כשעבודה אפשרית, 30 אלף</th><th>שירות כשעבודה אפשרית, 120 אלף</th></tr>TABLE</table></div>
<p>ספירות השירות מסכמות את כל ששת הרובוטים בחמשת העולמות. הן תלויות במספר ההזדמנויות ובאותה מדיניות; אינן חזרות עצמאיות ואינן מעידות לבדן על תועלת למקבל או על עלות מצטברת למבצע.</p>
<h2>העדפה שנלמדה או שבירת שוויון?</h2><p>כל ההערכות הורצו שוב ושוחזרו בדיוק, כדי לקרוא את ערכי הפעולות. העדפה ממשית פירושה שערך החלטת השירות גבוה מהערכים של עבודה ושל המתנה ביותר מ־10⁻⁸ — מעל לרעש שבירת השוויון. בבחירה אקראית נבדק ערך השירות הממוצע על המקבלים. ערכים שווים אינם ראיה שהלומד מעדיף לעזור.</p><div class="scroll"><table><tr><th>בחירה</th><th>צעדים</th><th>שירות כשעבודה אפשרית</th><th>העדפת שירות ממשית</th><th>כל הערכים אפס</th><th>זיכרון התחלתי לא־ידוע</th></tr>VALUES</table></div><p>הטורים יכולים לחפוף. גם הפרש ערכים חיובי אינו מוכיח שהעזרה אכן משתלמת או שיש מניע אלטרואיסטי; נדרשת בדיקה נגד־עובדתית עם הזיכרון.</p><h2>מבחן ההמשך</h2><p>אם נמצא שירות בזמן שעבודה אישית אפשרית, צריך להשוות אותו לעבודה מאותו מצב ועם הזיכרון המתאים. לא מספיק לספור פעולה, ולא נכון להשתמש בבדיקה הישנה שאינה נושאת זיכרון. אם אין שירות כזה, אין להסיק שזיכרון באופן כללי לא יכול לעזור — רק שהזיכרון המקומי המוגבל והתקציב האלה לא הראו זאת.</p>
<p>גם תוצאה חיובית אינה מראה זהות אלטרואיסטית או הדדיות מודעת. נשארים קירוב ערכים, חוסר התכנסות, הגאומטריה ואילוץ השירות העצמי כהסברים אפשריים. לא נבחרה שאלת תזה ואין טענת מקוריות.</p>
<p><a href="aggregate.json">סיכום מספרי</a> · <a href="summary.json">כל הזרעים</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',''.join(table)).replace('VALUES',''.join(value_rows)),encoding='utf8')


if __name__=='__main__':main()
