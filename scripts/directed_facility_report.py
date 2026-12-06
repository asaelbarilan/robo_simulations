import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_facility_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());diags=json.loads((ROOT/'diagnostics.json').read_text())
    assert len(rows)==12 and len(diags)==12
    fig,ax=plt.subplots(figsize=(8,4));table=''
    labels=[]
    for k,(allow,selection) in enumerate(( (a,m) for a in (False,True) for m in ('random','learned'))):
        vals=[r for r in rows if r['allow_self']==allow and r['selection']==selection]
        ax.scatter([k]*3,[r['material'] for r in vals],s=60)
        labels.append(f"{'self allowed' if allow else 'others only'}\n{selection} recipient")
    ax.set_xticks(range(4),labels);ax.set_ylabel('Material return / 1920 seconds');fig.tight_layout();fig.savefig(ROOT/'comparison.png',dpi=160);plt.close(fig)
    for r in rows:
        d=next(x for x in diags if x['name']==r['name']);cases=[a for c in d['cases'] for a in c['changes']]
        mutual=sum(x['own']>1e-6 and x['others']>1e-6 for x in cases);costly=sum(x['own']< -1e-6 and x['others']>1e-6 for x in cases)
        table+=f"<tr><td>{r['seed']}</td><td>{'מותר' if r['allow_self'] else 'אסור'}</td><td>{r['selection']}</td><td>{r['material']:.1f}</td><td>{r['services']:.1f}</td><td>{r['transferred_to_others']:.1f}</td><td>{mutual}/18</td><td>{costly}/18</td></tr>"
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שירות ממוקד ותלות בין רובוטים</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1000px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>שירות למסלול מסוים: תלות, בחירה ולמידה</h1><p>6 בדצמבר 2026. הרחבת משימת המתקן התלת־ממדי; ה-goal עדיין פעיל.</p>
<p><strong>ממצא ראשוני:</strong> כאשר שירות עצמי אסור, נלמדה החלטה לשרת אחרים בשלושת זרעי הבחירה האקראית. בבחירת מקבל נלמדת, אחד משלושת הזרעים נתקע. כאשר שירות עצמי מותר והבחירה נלמדת, לא בוצעה תחזוקה מועילה למסלולי אחרים בהערכות. התלות במשימה משנה את ההתנהגות, אך אין כאן הוכחה להעדפה אלטרואיסטית.</p>
<h2>מה השתנה בעולם?</h2><p>לכל רובוט מסלול משלוחים ועומס משלו. שירות כולל נסיעה ממשית לעמדה של המקבל ומפחית רק את העומס במסלולו, לאחר ההגעה. הרובוט משלם 0.4 על תחילת שירות וזמן נסיעה; משלוח אישי מכניס 4. העולם אינו מתאפס בין משלוחים ואין תגמול על טובת האחרים.</p>
<p>איסור שירות עצמי הוא אילוץ יכולת מופשט שנועד לבדוק תלות; לא הוכחנו שהוא מייצג מגבלת חומרה מסוימת. המסלולים חוצים זה את זה ללא פיזיקת התנגשויות או תיקון מכני. מדי העומס של המועמדים גלויים באופן אידיאלי; זו אינה הדגמת ראייה מציאותית בלי תקשורת.</p>
<h2>מה נלמד?</h2><p>בכל התנאים נלמדת ההחלטה לעבוד, להמתין או לשרת. בתנאי האקראי נבחר מקבל כשיר באקראי אם הוחלט לשרת. בתנאי הנלמד הפעולה נבחרת לפי הערך של המועמדים. החקירה דוגמת עבודה/המתנה/שירות באותה הסתברות בשני התנאים, ורק אז מקבל. אין שותף מתוכנת להחזיר עזרה.</p>
<p>הקלט כולל עומס אישי, עומס המקבל, מרחק והאם זה שירות עצמי. אין זהות פרטנית, היסטוריית עזרה או תגמולי שותפים. פונקציית ערך השירות משותפת בין מועמדים בעלי אותם מאפיינים בתוך כל רובוט. לכן זו בחירת יעד שירות לפי תכונות, לא בחירת חבר לפי מוניטין.</p>
<p>12 אימונים: שישה רובוטים, שלושה זרעים, שני תנאי יכולת ושני מנגנוני בחירה, 30 אלף שניות אימון לכל מודל. חמישה עולמות חדשים של 1,920 שניות להערכה. אין בחירת המודל המוצלח ביותר.</p>
<img src="comparison.png" alt="תועלת בכל זרעי האימון"><div class="scroll"><table><tr><th>זרע</th><th>שירות עצמי</th><th>בחירת מקבל</th><th>תועלת</th><th>שירותים</th><th>עומס שהוסר לאחרים</th><th>תרומה המשתלמת גם למבצע</th><th>תרומה יקרה למבצע</th></tr>TABLE</table></div>
<p>שני הטורים האחרונים מבוססים על מניעת כל שירות לאחרים מרובוט אחד, בהערכה קפואה: שלושה עולמות נוספים כפול שישה תפקידים לכל מודל. תרומה יקרה פירושה שהמבצע מפסיד והאחרים מרוויחים ביחס למניעת השירות. אלה 18 התערבויות תלויות, לא זרעי אימון עצמאיים. שירות עצמי, כשמותר, אינו נחסם.</p>
<h2>סרטונים — אותו זרע ראשון בשתי השיטות</h2><p><a href="replay_random/index.html">בחירת מקבל אקראית: משימה פעילה</a> · <a href="replay_learned/index.html">בחירת מקבל נלמדת: ההרצה שנתקעה</a>. שניהם מזרע 1201 ובעולם 3500000; לא נבחרו לפי הצלחה.</p>
<h2>מה עדיין לא ידוע?</h2><p>הבדיקה אינה מפרידה עדיין זיכרון חברתי, זיהוי שותפים והדדיות. נדרשות בדיקות אימון ארוך, ערבוב שותפים, המשך למידה וניצול. השוואת היכולת לשירות עצמי משנה גם את מקבלי השירות האפשריים ואת זמני הנסיעה, ולכן אינה שינוי נקי בפרמטר אלטרואיזם. למדנו שתלות פיזית יכולה ליצור שירות שנלמד מתגמול אישי, אך בחירה עשירה יותר אינה מבטיחה תוצאה טובה יותר.</p>
<p><a href="protocol.json">פרוטוקול</a> · <a href="diagnostics.json">ההתערבויות המלאות</a> · <a href="../private_reward_index.html">כל רצף המחקר</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table),encoding='utf8')


if __name__=='__main__':main()
