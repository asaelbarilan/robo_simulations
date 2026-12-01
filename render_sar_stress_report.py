"""Publish all completed SAR conditions and predetermined replay examples."""
from pathlib import Path
import json,shutil

ROOT=Path(__file__).resolve().parent
source=ROOT/'outputs/sar_stress'
dest=ROOT/'examples/sar_stress'
manifest=json.loads((source/'manifest.json').read_text())
assert manifest['status']=='complete' and manifest['runs']==160
dest.mkdir(parents=True,exist_ok=True)
for name in ['manifest.json','runs.json','summary.json','paired_contrasts.json','communication_effect.png']:
    shutil.copy2(source/name,dest/name)
for name in ['replay_radio','replay_no_radio']:
    shutil.copytree(source/name,dest/name,dirs_exist_ok=True)
cf=json.loads((ROOT/'outputs/counterfactual/results.json').read_text())
(dest/'counterfactual.json').write_text(json.dumps(cf,indent=2),encoding='utf8')
summary=json.loads((dest/'summary.json').read_text())
runs=json.loads((dest/'runs.json').read_text())
parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><title>חילוץ בעומס: תקשורת, סיכון ואובדן</title>',
 '<style>body{font:18px/1.7 system-ui;max-width:1200px;margin:36px auto;padding:20px;color:#24324b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:9px}img{width:100%}.note{background:#fff2da;padding:18px}a{color:#155eaa}article{margin:25px 0}</style>',
 '<h1>160 הרצות חילוץ: מתי תיאום משנה את התוצאה?</h1>',
 '<p class="note">ניסוי חקרני במודל קינמטי עם מדיניות יוריסטית קבועה. לא אומן מודל, ואין טענת אלטרואיזם, מקוריות או אימות בטיסה פיזית. כל 16 התנאים שנקבעו מראש נשמרו.</p>',
 '<p>שישה רחפנים, 12 משימות, 40 שניות, חישה מקומית בטווח 6 מטר. גורמים: רדיו כן/לא, אובדן רחפן 0 בשנייה 12 כן/לא, קצב סכנה סביבתית 0/0.02, ודרישה לסוכן אחד/שניים בכל חילוץ. עשרה זרעים חדשים 2060–2069; מיקומי המשימות ושדות האקראיות אומתו כזהים בתוך כל זרע.</p>',
 '<h2>התוצאה העיקרית והגבול שלה</h2>',
 '<p>במשימות זוגיות, ההפרש הממוצע לטובת רדיו היה 1.4–1.8 חילוצים מתוך 12 בארבעת תנאי הסיכון והאובדן. במשימות יחיד, הממוצעים היו קרובים לתקרה וההפרש נע בין ‎−0.2 ל־+0.2 חילוצים. אי אפשר להסיק שהתקשורת אינה מועילה במשימות יחיד: המדידה שם עדיין מוגבלת באפקט תקרה.</p>',
 '<p>זו אינטראקציה בין דרישת המשימה לבין מנגנון התיאום במודל הזה. ההודעות מעבירות גם גילויים וגם כוונות; לכן נדרש ניסוי נוסף כדי לבודד את התרומה של כל סוג מידע. מרווחי bootstrap הם נקודתיים על עשרה זרעי פיתוח, ללא תיקון להשוואות מרובות. חלקם כוללים אפס.</p>',
 '<img src="communication_effect.png" alt="השפעת רדיו על שיעור החילוצים בארבע קבוצות משימה וסיכון">',
 '<h2>כל התנאים</h2><table><tr><th>רדיו</th><th>אובדן מתוזמן</th><th>קצב סכנה</th><th>סוכנים נדרשים</th><th>חילוצים ממוצעים / 12</th><th>השלמה מלאה</th><th>שורדים עד סיום/דדליין</th><th>טווח חילוצים שנצפה</th></tr>']
for r in summary:
    m=r['means']
    parts.append('<tr>'+''.join(f'<td>{x}</td>' for x in [
        'כן' if r['communication'] else 'לא','כן' if r['loss_agent']==0 else 'לא',r['hazard_rate'],r['coalition'],
        f'{12*m["rescued_fraction"]:.1f}',f'{100*m["completed"]:.0f}%',f'{m["survivors_at_endpoint"]:.1f}',str(r['rescued_range'])])+'</tr>')
parts += ['</table>',
 '<h2>הדגמות שנבחרו לפני שראינו את התוצאות</h2>',
 '<p>שני הרינדורים מציגים את זרע 2060, משימה זוגית, סכנה סביבתית ואובדן מתוזמן. זהו הזוג הראשון לפי הפרוטוקול, לא זוג שנבחר כדי להדגים הצלחה. דווקא בו התקבלו 9 חילוצים ללא רדיו ו־7 עם רדיו; בתנאי הרדיו היו ארבעה אובדנים בהתנגשויות. ההיוריסטיקה אינה בקר בטיחות מובטח, ודוגמה יחידה אינה מסכמת את הממוצע.</p>',
 '<p><a href="replay_no_radio/index.html">צפייה בנחיל ללא רדיו</a> · <a href="replay_radio/index.html">צפייה באותו תרחיש עם רדיו</a></p>',
 '<h2>מתי סופרים אובדן?</h2>',
 f'<p>{sum(r["completed"] for r in runs)} מתוך 160 המשימות הושלמו במלואן. נרשמו בסך הכול {sum(r["losses_after_completion"] for r in runs)} אובדנים לאחר שהחילוץ כבר הסתיים. הם נשמרים בנתונים, אך אינם מעורבבים עם שרידות עד סיום המשימה. למשימה שלא הסתיימה זמן ההשלמה הוא null, והזמן הקטום עד הדדליין נשמר במדד נפרד.</p>',
 '<h2>תרומה נגד־עובדתית והגדרת עלות אישית</h2>',
 '<p>בניסוי נפרד, בשלושה זרעים ובלי האובדן המתוזמן, הוחלפה מדיניות של סוכן אחד בהישארות במקום. שאר הסוכנים המשיכו עם אותה מדיניות תגובתית. מול חלופה זו, הפעלת הסוכן הוסיפה חילוצים ב־12 מתוך 18 השוואות, הפחיתה אותם ב־4 ולא שינתה אותם ב־2.</p>',
 '<p>לצורך בדיקת רגישות בלבד הוגדר ציון פרטי: קרדיט חילוץ של הסוכן פחות מקדם עלות כפול מרחק טיסה. במספר ההשוואות שבהן התרומה למשימה חיובית והציון הפרטי נפגע התקבלו 0, 3 ו־12 מקרים, עבור מקדמים 0, 0.01 ו־0.1 בהתאמה. אין לבחור מקדם כדי לייצר אלטרואיזם: הוא צריך להיגזר מהמשמעות המחקרית של אינטרס הסוכן.</p>',
 '<p>זוהי מדידת השתתפות במחיר מוגדר, לא הוכחת מניע אלטרואיסטי. הסוכן הנייח עדיין נוכח פיזית ויכול לסייע אם משימה קרובה אליו; זו אינה השבתה. תוצאת הצוות כוללת את תרומת הסוכן עצמו, ולא בודדה תועלת למקבלים אחרים. החלופה הנייחת גם אינה בהכרח החלופה האנוכית המיטבית. <a href="counterfactual.json">הגדרות וכל 18 ההשוואות</a>.</p>',
 '<h2>מה ניתן לבדוק בהמשך, בלי לבחור תזה</h2><ul>',
 '<li>הפרדת גילוי משימות מהודעות כוונה, ובדיקה מול כלל תיאום חלופי.</li>',
 '<li>השוואת שרידות כישורים וסיכון משימתי מעבר למספר הסוכנים השורדים.</li>',
 '<li>בדיקה אם מדיניות נלמדת מוסיפה מעבר להיוריסטיקה, תחת אותו מידע ותקציב — רק לאחר הגדרה של תגמולים ובקרות.</li>',
 '</ul><p>פרמטר social_weight ביוריסטיקה הנוכחית תלוי בהודעות כוונה; ללא רדיו הוא אינו משפיע. לכן אין להציג את ענף ה״ללא רדיו״ כמבחן לאלטרואיזם נלמד.</p>',
 '<p><a href="manifest.json">תצורות וגרסאות קוד</a> · <a href="runs.json">כל ההרצות והאירועים</a> · <a href="paired_contrasts.json">32 השוואות פקטוריאליות מזווגות</a></p>',
 '<p>שחזור: <code dir="ltr">python experiments_sar_stress.py</code>, אחריו <code dir="ltr">python experiments_counterfactual.py</code> ו־<code dir="ltr">python render_sar_stress_report.py</code>.</p></html>']
(dest/'index.html').write_text('\n'.join(parts),encoding='utf8')
print(dest/'index.html')
