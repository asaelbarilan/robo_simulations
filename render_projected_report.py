"""Render completed projected sweep results; does not run or select experiments."""
from pathlib import Path
import json
import shutil

ROOT=Path(__file__).resolve().parent
source=ROOT/'outputs/projected_sensitivity'
dest=ROOT/'examples/projected_sensitivity'
manifest=json.loads((source/'manifest.json').read_text())
if manifest['status']!='complete': raise RuntimeError('Experiment is not complete')
rows=json.loads((source/'summary.json').read_text())
dest.mkdir(parents=True,exist_ok=True)
for name in ['manifest.json','runs.json','summary.json','sensitivity.png']:
    shutil.copy2(source/name,dest/name)
parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><title>רגישות מתכנן הגרדיאנט</title>',
 '<style>body{font:18px/1.7 system-ui;max-width:1150px;margin:36px auto;padding:20px;color:#24324b}td,th{padding:10px;border:1px solid #ccc}table{border-collapse:collapse;width:100%}img{width:100%}.note{padding:18px;background:#fff3d7}a{color:#155eaa}</style>',
 '<h1>בדיקת רגישות של מתכנן הגרדיאנט</h1>',
 '<p class="note">שחזור מנגנון עם בחירות מספריות מפורשות, לא שחזור ניסויי המחברים. מידע ותוכניות משותפים, ללא RL, דינמיקת טיסה או אובדן סוכנים מדוגם.</p>',
 f'<p>{manifest["runs"]} הרצות: שלוש סקאלות λ × שתי פרשנויות לחפיפה עצמית × תועלת פרטית/חברתית × {len(manifest["seeds"])} זרעי פיתוח. בכל הרצה {manifest["steps"]} צעדי ביצוע ו־{manifest["iterations"]} צעדי גרדיאנט לסוכן בכל תכנון מחדש.</p>',
 '<p>הגדלת כל ערכי λ באותו יחס משמרת את היחסים החברתיים, ומשנה את קנס הסיכון הפרטי. להערכה נשמרו ערכי נכסים קבועים [40,40,15,15] בכל התנאים. סקאלות התועלת אינן מדדי ההצלחה.</p>',
 f'<p>בממוצע: אי־הוודאות ירדה ב־{sum(r["mean_difference"]["mean_uncertainty"]<0 for r in rows)} מתוך {len(rows)} התנאים, והחשיפה המשוקללת עלתה ב־{sum(r["mean_difference"]["fixed_asset_exposure"]>0 for r in rows)} תנאים. אין יתרון עקבי בשני המדדים. אין להסיק מכך כשל של מאמר המקור, שהמימוש ופרמטריו אינם משוחזרים במלואם.</p>',
 '<p>הטבלה מציגה הבדל חברתי פחות פרטי, מזווג לפי זרע. בשני המדדים ערך שלילי עדיף. בסוגריים טווח ההבדלים שנצפה בזרעים — לא רווח סמך.</p>',
 '<table><tr><th>סקאלת λ</th><th>חפיפה עצמית</th><th>הפרש אי־ודאות</th><th>הפרש חשיפה בערכי נכסים קבועים</th></tr>']
for r in rows:
    def fmt(metric):
        mean=r['mean_difference'][metric]
        low,high=r['observed_range'][metric]
        return f'{mean:+.5f} [{low:+.5f}, {high:+.5f}]'
    parts.append(f'<tr><td>{r["scale"]}</td><td>{"כלולה" if r["self_overlap"] else "לא כלולה"}</td><td dir="ltr">{fmt("mean_uncertainty")}</td><td dir="ltr">{fmt("fixed_asset_exposure")}</td></tr>')
parts += ['</table><img src="sensitivity.png" alt="הבדלים מזווגים בכיסוי ובחשיפה לפי סקאלת הסיכון והחפיפה">',
 '<p>ההבדלים אינם מבודדים עלות אישית של עזרה ואינם הוכחה לאלטרואיזם. שינוי בכיוון האפקט בין תנאים או זרעים מחייב להציג פשרה ותלות בפרמטרים. גם התאמה עקבית במדגם קטן אינה מבססת הכללה.</p>',
 '<p>בחירות שחזור: α=β=0.1, אינטגרציית אמצע תא 40×40, נגזרות נומריות מרכזיות, הטלה על אילוצי המסלול, הקטנת צעד כשנדרש וסבב סוכנים סדרתי. בכל צעד מאתחלים מסלולים ישרים אפשריים בזוויות אקראיות משותפות בין תנאי ההשוואה. לא הועתקו נגזרות מודפסות שאינן עקביות עם התועלת שהוגדרה.</p>',
 '<p>לצורך בדיקת המנגנון משתמשים בפונקציית המידע המסומנת כפי שנכתבה. פרשנות זו אינה זהה אוטומטית לרווח מידע חיובי או להפרש אנטרופיה מדויק. פרמטרים ואלגוריתם מחברים מלאים לא אותרו.</p>',
 '<h2>פשרת כיסוי–חשיפה בין התצורות שנבדקו</h2><p><a href="pareto.png">גרף ההשוואה</a> ו־<a href="pareto.json">נתוני אי־השליטה</a> מציגים רק ממוצעים של 12 התצורות שנוסו. הנקודות שאינן נשלטות אינן חזית אופטימלית של כל המדיניות האפשרית, ואי־השליטה אינה מסקנה סטטיסטית.</p>',
 '<p><a href="manifest.json">הנחות ותצורה</a> · <a href="summary.json">סיכומים וכל ההפרשים המזווגים</a> · <a href="runs.json">מסלולים גולמיים ואבחוני אופטימיזציה</a></p>',
 '<p>הרצה: <code dir="ltr">python experiments_projected.py --seeds 5 --steps 15 --iterations 4</code></p></html>']
(dest/'index.html').write_text('\n'.join(parts),encoding='utf8')
print(dest/'index.html')
