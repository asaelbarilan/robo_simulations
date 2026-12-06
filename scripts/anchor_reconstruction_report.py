"""Readable, mobile-first status for the literature-first reproduction track."""
from pathlib import Path
import json, html
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/anchor_reconstruction_pilot_v1'
summary=json.loads((OUT/'summary.json').read_text())
labels={'mean_uncertainty':'אי־ודאות ממוצעת (נמוך עדיף)',
        'raw_executed_exposure':'חשיפה מצטברת של הצוות',
        'value_weighted_exposure':'חשיפה משוקללת בערך הרובוטים',
        'minimum_executed_pairwise_distance':'מרחק מזערי לאורך ההרצה'}
metrics=''.join(f'<li>{name}: אישי <b>{summary["private"][key]:.4f}</b>; חברתי <b>{summary["social"][key]:.4f}</b></li>' for key,name in labels.items())
body='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>שחזור תחילה — מצב העבודה</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f2f5fa;color:#172438;font:18px/1.8 Arial,sans-serif}main{max-width:850px;margin:auto;padding:22px}section{background:white;padding:22px;margin:20px 0;border:1px solid #ced9e5;border-radius:12px}h1{font-size:28px;line-height:1.4}h2{font-size:22px}a{color:#0755a0;overflow-wrap:anywhere}img{width:100%;height:auto}.notice{background:#fff3cf}li{margin-bottom:10px}code{direction:ltr;unicode-bidi:embed} @media(max-width:500px){main{padding:12px}section{padding:16px}body{font-size:17px}}
</style><main><h1>קודם לשחזר, אחר כך להרחיב</h1><p>עדכון 6 בדצמבר 2026 · בדיקה ממוקדת ראשונית; אין כאן טענה לסקר ספרות מלא חדש.</p>
<section class="notice"><h2>זהו דוח פיילוט היסטורי</h2><p>הסטטוסים בהמשך מתארים את זמן הפיילוט הראשון. מאז הורצו גם ניסויי SocialJax ומשחקים חוזרים. למצב הנוכחי ראו <a href="../private_reward_index.html">דף המחקר העדכני</a> ואת <a href="../anchor_warm_start_study_v1/index.html">בדיקת הרגישות לאתחול המסלולים</a>. הנתונים המקוריים נשמרו.</p></section><section><h2>על כמה משימות אימנו?</h2><p>בסדרת הלמידה האחרונה: משפחה אחת של משלוחים ותחזוקת מסלולים במתקן מתמשך. זיכרון, שירות עצמי, בחירת שותפים ותקציבי אימון הם תנאי ניסוי בתוך אותה משפחה. אין בכך בדיקה של מגוון משימות בעולם האמיתי.</p></section>
<section><h2>מאמר העוגן</h2><p><a href="https://arxiv.org/html/2608.28409v1">Cooperative Risk-Aware Exploration… (2026)</a>: חקירה מישורית בארבעה רובוטים, חמש תצורות ו־50 חזרות לכל תצורה. השוואה בין תכנון אישי לחברתי; מדדים של אי־ודאות, חשיפה, חשיפה משוקללת ומרחק בין רובוטים. המשקלים החברתיים נתונים מראש והמסלולים משודרים. מודגמת גם הפעלה ברובוטים גלגליים. זה אינו אימון RL להיווצרות אלטרואיזם.</p></section>
<section class="notice"><h2>מה הצלחנו לשחזר עד כה?</h2><p>קיימים מימוש עצמאי של המשוואות ובדיקות מספריות. כעת נוספה הרצה של המתכנן לאורך 15 צעדים, בשלושה זרעים ובשני תנאים — שש הרצות. זהו שחזור חלקי עם הנחות מפורשות, לא שחזור הגרפים שפורסמו.</p><p>לא אותר קוד מחברים מאומת למאמר העוגן בחיפוש הנוכחי. משך ההרצה, פרמטרי עלות, פרטי האופטימיזציה והפרעות האתחול אינם משוחזרים. לא מחליפים אותם בשקט ולא מכוונים אותם כדי לקבל תוצאה רצויה.</p></section>
<section><h2>תוצאות הפיילוט שלנו</h2><p>ממוצע של שלוש הרצות בכל תנאי; אלה מדדי המימוש שלנו. המרחק הוא המינימום בין כל הזוגות בכל הזמנים, כולל תחילת ההרצה.</p><ul>METRICS</ul><img src="paths.png" alt="מסלולי ארבעת הרובוטים בזרע הראשון שהוגדר מראש"><p>האיור מציג את הזרע הראשון שנקבע, ללא בחירה לפי התוצאה. חשיפה כאן היא מדד שדה — לא מספר רחפנים שהושבתו. אין להסיק מפיילוט קצר על תוצאה מובהקת או על הצלחת שחזור המאמר.</p></section>
<section><h2>מה בדקו במאמרים נוספים?</h2><ul>
<li><a href="https://arxiv.org/abs/1702.03037">Sequential Social Dilemmas, 2017</a>: שני משחקים, Gathering ו־Wolfpack. סוכנים עם רשתות Q נפרדות ותועלת אישית; נבדקת תלות ההתנהגות בתנאי הסביבה. טרם שוחזר כאן.</li>
<li><a href="https://arxiv.org/html/2503.14576v3">SocialJax, גרסת 2026</a>: תשע סביבות במאמר, כולל Clean Up, שלוש גרסאות Harvest, Coins, Coop Mining, Mushrooms, Gift Refinement ו־Prisoner’s Dilemma: Arena. משווים גם IPPO עם תגמול אישי וגם שיטות עם תמריץ קבוצתי/חברתי. <a href="https://github.com/cooperativex/SocialJax">קוד המחברים</a> זמין ברישיון Apache-2.0; טרם הורץ כאן. מספר הסביבות במאגר העדכני אינו בהכרח מספר הסביבות במאמר.</li>
<li><a href="https://faculty.sites.uci.edu/robotecology/hamiltons-rule-for-enabling-altruism-in-multi-agent-systems/">Hamilton’s Rule, 2025</a>: ניווט בין נקודות עם בקרה שיתופית ודרגות חשיבות. המקור שנבדק כעת הוא תקציר המחברים; פירוט הניסוי ושחזורו עדיין דורשים בדיקת טקסט מלא.</li>
</ul></section>
<section><h2>סדר ההמשך</h2><ol><li>להשלים את התאמת המתכנן למאמר העוגן ואת בדיקת הרגישות לפרטים החסרים; אין כרגע בסיס לטעון לשחזור מספרי מלא.</li><li>לשחזר את קו הבסיס בעל התגמול האישי בקוד SocialJax, תחילה ב־Clean Up וב־Harvest. תגמול קבוצתי יהיה תנאי השוואה מסומן בלבד.</li><li>רק לאחר השוואה למאמרים, להעביר מנגנון מתאים לסביבה התלת־ממדית. שאלת ההיווצרות מתגמול אישי נשארת פתוחה.</li></ol></section>
<section><h2>קבצים ושקיפות</h2><p><a href="protocol.json">תצורה, הנחות וחתימת הקוד</a> · <a href="summary.json">תוצאות מסכמות</a></p><p>RAW</p></section></main></html>'''
raw=' · '.join(f'<a href="{mode}_{seed}.json">{mode} {seed}</a>' for seed in [1601,1602,1603] for mode in ['private','social'])
(OUT/'index.html').write_text(body.replace('METRICS',metrics).replace('RAW',raw),encoding='utf-8')
print(OUT/'index.html')
