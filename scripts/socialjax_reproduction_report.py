from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/socialjax_official_smoke_v1'
rows=[]
for family in ['socialjax_official_smoke_v1','socialjax_independent_smoke_v1']:
    for task in ['cleanup','harvest_open']:
        path=ROOT/'examples'/family/f'{task}_result.json'
        if path.exists():
            r=json.loads(path.read_text())
            rows.append(dict(family=family,task=task,seconds=r['elapsed_seconds'],optimizer_steps=r['optimizer_steps']))
(OUT/'execution_summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
items=''.join(f'<li>{r["task"]} · {"רשת משותפת" if r["family"]=="socialjax_official_smoke_v1" else "רשת נפרדת לכל סוכן"}: הסתיים, {r["seconds"]:.1f} שניות; <a href="../{r["family"]}/{r["task"]}_result.json">פלט מלא</a> · <a href="../{r["family"]}/{r["task"]}_protocol.json">תצורה</a></li>' for r in rows)
episode_rows=[]
for task in ['cleanup','harvest_open']:
    f=ROOT/'examples/socialjax_independent_episode_check_v1'/f'{task}_result.json'
    if f.exists():
        r=json.loads(f.read_text())
        episodes=round(sum(r['metrics']['returned_episode'])*250*2)
        episode_rows.append(f'<li>{task}: הסתיימו {episodes} אפיזודות סביבה ב־4,000 צעדים מצטברים; {r["elapsed_seconds"]:.1f} שניות. <a href="../socialjax_independent_episode_check_v1/{task}_result.json">תוצאות</a>.</li>')
episode_section=('<section><h2>בדיקת אפיזודות שלמות</h2><p>תגמול אישי, שבע רשתות נפרדות, זרע אחד. אלה בדיקות ריצה ארוכות יותר, ולא ראיה להתכנסות או לעזרה.</p><ul>'+''.join(episode_rows)+'</ul></section>') if episode_rows else ''
body='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>הרצת קוד המחברים — SocialJax</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f2f5fa;color:#162538;font:18px/1.8 Arial;margin:0}main{max-width:850px;margin:auto;padding:20px}section{padding:22px;background:white;border:1px solid #ced9e5;border-radius:12px;margin:20px 0}h1{font-size:28px;line-height:1.4}h2{font-size:22px}a{color:#0755a0;overflow-wrap:anywhere}li{margin:12px 0}.notice{background:#fff1c9}code{overflow-wrap:anywhere} @media(max-width:500px){main{padding:12px}section{padding:16px}body{font-size:17px}}</style><main><h1>עברנו להרצת קוד המחברים</h1><p>6 בדצמבר 2026 · מסלול שחזור לפני הרחבה</p>
<section><h2>מה בוצע?</h2><p>הורדנו את <a href="https://github.com/cooperativex/SocialJax/releases/tag/socialjax_v1.1.0">גרסת השחזור שהמחברים מציינים, 1.1.0</a>, והקמנו סביבת Python נפרדת. הקוד המקורי לא נערך. ההרצות משתמשות ב־CPU בלבד, ללא העלאת נתונים לשירות ניטור.</p><p>קיבוע המקור: <code>ac976f2911a2831760b53ac89a5c4229b1c6e12d</code>. ספריות הליבה תואמות לדרישות המאגר; CUDA הוחלפה ב־CPU. שאר הגרסאות שהותקנו מתועדות ב<a href="requirements-cpu-lock.txt">קובץ הנעילה</a>.</p></section>
<section><h2>שתי משימות מקוריות, שבעה סוכנים</h2><p><b>Clean Up:</b> איסוף תפוחים, שחידושם תלוי בניקוי נהר. הניקוי אינו מזכה בתגמול ישיר.</p><p><b>Harvest Open:</b> איסוף משאב מתחדש; קצב ההתחדשות תלוי במשאבים שנותרו. שיתוף פעולה יכול להתבטא בריסון האיסוף, בלי פעולת עזרה מפורשת.</p><ul>ITEMS</ul></section>
<section class="notice"><h2>מה ההרצה אינה מראה?</h2><p>אלה בדיקות תקינות של 128 צעדי סביבה מצטברים לכל הרצה, עם שני מופעי סביבה ושני עדכוני PPO. בכל רשת בוצעו 32 צעדי אופטימיזציה. זה רחוק מתקציב ברירת המחדל במאגר, 100 מיליון צעדים. אין כאן שחזור של עקומות המאמר ואין טענה לעזרה שנלמדה.</p><p>אורך האפיזודה נשאר 1,000 צעדים, ולכן אף אפיזודה לא הסתיימה. אפסים במדד החזר אפיזודה אינם עדות לכישלון המדיניות. ב־Clean Up גם התגמול המיידי במדגם הקצר היה אפס; עדכוני רשת לבדם אינם ראיה ללמידת משימה.</p></section>
<section><h2>ביקורת התגמול והלמידה</h2><ul><li>נבחר במפורש <code>reward=individual</code>; ברירת המחדל בקובצי המשימות היא תגמול משותף.</li><li>בענף האישי בקוד, תגמול האיסוף מוכפל במספר הסוכנים. זהו שינוי קנה מידה של תגמול אישי, לא תגמול על הישגי אחרים. יש לשמרו בשחזור ולדווח יחידות כשמשווים תגמולים.</li><li>אפשרויות SVO, סלידה מאי־שוויון והעברת תגמול כבויות כברירת מחדל בענף שנבדק.</li><li>שיתוף רשת הוא ציר ניסוי נפרד מתגמול משותף. במסלול הרשתות הנפרדות, הקוד המקורי משתמש באותו מפתח אקראי לאתחול כל הרשתות וגם לדגימת פעולות באותו צעד. הן נפרדות בפרמטרים, אך אינן בעלות זרמי אקראיות עצמאיים.</li><li>מדד <code>clean_action_info</code> בקוד הוא תדירות פעולת ניקוי מוכפלת באורך אפיזודה; אין לפרשו כמספר פעולות שבוצעו בבדיקה הקצרה. מדד <code>waste_cleared</code> מחושב כמלאי תאים נקיים, ולא כתרומה סיבתית של סוכן.</li></ul></section>
<section><h2>מגבלת גרסת השחזור</h2><p>המחברים מזהירים שגרסאות מאוחרות תיקנו חפיפה בין סוכנים ושינו בכך את הדינמיקה. נשמור הפרדה בין שחזור הגרסה המקורית לבין בדיקה בגרסה המתוקנת. הצלחה בגרסה עם הבאג לא תספיק למסקנה על רובוטים.</p></section>
<section><h2>מה נדרש לפני מסקנה מדעית?</h2><ol><li>הרצות הכוללות אפיזודות שלמות, שמירת מדיניות והערכה נפרדת.</li><li>התאמת תקציבי האימון והזרעים לפרוטוקול המאמר; בדיקה של קנה המידה החישובי לפני ריצות ארוכות.</li><li>שחזור קווי הבסיס בתגמול אישי וברשתות נפרדות, לצד תנאי השוואה מסומנים.</li><li>מדידת תועלת אישית, עלות העזרה ועמידות לשותפים חדשים. ניקוי אקראי או תוצאה קבוצתית טובה אינם כשלעצמם ראיה לאלטרואיזם.</li></ol><p><a href="../anchor_reconstruction_pilot_v1/index.html">מצב שחזור מאמר העוגן</a> · <a href="https://arxiv.org/html/2503.14576v3">מאמר SocialJax</a></p></section></main></html>'''
budget_note='<section><h2>פער בין ברירת המחדל למאמר</h2><p>טבלה 8 במאמר מציינת 300 מיליון צעדי אימון ל־IPPO, בעוד קובץ ברירת המחדל בגרסה שנבדקה מציין 100 מיליון. יש לשחזר את תקציב המאמר במפורש; הרצת ברירת המחדל לבדה אינה התאמה מלאה. טרם שוחזרו עקומות הלמידה.</p><p>בנספח C המחברים משווים גם רשתות משותפות ונפרדות. לכן המסלול של רשתות נפרדות הוא תנאי שיש לו מקור במאמר, ולא הרחבה שהמצאנו.</p></section>'
gpu_section=''
gpu_result=ROOT/'examples/socialjax_gpu_feasibility_v1/cleanup_result.json'
if gpu_result.exists():
    g=json.loads(gpu_result.read_text())
    gpu_section=f'''<section><h2>בדיקת היתכנות ב־GPU</h2><p>Clean Up בלבד: שבע רשתות נפרדות, תגמול אישי שנבדק בזמן הריצה, שמונה סביבות מקבילות, שני עדכוני PPO ו־16 אפיזודות סביבה שלמות. כל רשת ביצעה 64 צעדי אופטימיזציה. זמן הידור ואימון: {g['elapsed_seconds']:.1f} שניות, ללא זמן טעינת הספריות.</p><p>הקטנת האצווה מ־256 לשמונה סביבות משנה את פרוטוקול האימון. זו בדיקת היתכנות ולא שחזור עקומות הלמידה, ולא ראיה לאלטרואיזם. נשמרו גם החזרי האפיזודה האחרונה של כל שבעת הסוכנים בכל סביבה; מדדי הלולאה המקורית לבדם מתייחסים לסוכן הראשון.</p><p><a href="../socialjax_gpu_feasibility_v1/cleanup_protocol.json">הגדרות ומקור</a> · <a href="../socialjax_gpu_feasibility_v1/cleanup_result.json">תוצאות מלאות</a></p></section>'''
    body=body.replace('ההרצות משתמשות ב־CPU בלבד','הבדיקות הראשונות משתמשות ב־CPU; בהמשך נוספה בדיקת GPU נפרדת')
(OUT/'index.html').write_text(body.replace('ITEMS',items).replace('</main>',episode_section+gpu_section+budget_note+'</main>'),encoding='utf-8')
print(json.dumps(rows))
