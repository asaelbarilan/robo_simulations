import json
from pathlib import Path
import html


def main():
    data=json.loads(Path('docs/partner_choice_review_2026.json').read_text())
    root=Path('examples/partner_choice_review_v1');root.mkdir(exist_ok=True)
    (root/'sources.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    summaries={
        'choice2020':'נלמדות גם בחירת השותף וגם הפעולה, מתוך רווח המשחק האישי. עם זאת, היסטוריית פעולות האחרים גלויה, ונבחר אינו יכול לסרב למפגש.',
        'topology2026':'תוספת זהות בינארית של השותף הקשתה על שיתוף פעולה כשהיסטוריית הפעולות הייתה קצרה. זהו ממצא תלוי־תנאים, לא כלל שלפיו זהות תמיד מזיקה.',
        'dynamics2026':'ניתוח של לומדי תועלת אישית, אבל כללי הישארות והחלפת שותפים מוגדרים מראש. אין לראות בכך למידה עצמאית של כלל ההחלפה.'}
    cards=''.join(f'<article id="{w["id"]}"><h2>{html.escape(w["title"])}</h2><p>{summaries[w["id"]]}</p><a href="{w["url"]}">למאמר המקורי</a></article>' for w in data['works'])
    page='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>בחירת שותפים — ספרות ובקרות</title><style>body{font:19px/1.8 Arial;max-width:950px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:28px}h2{font-size:22px}article{padding:16px;border:1px solid #bdc9d8;background:white;margin:20px 0}a{color:#174c9b}.edge{padding:12px;margin:8px 0;border-right:4px solid #5479a3}</style>
<h1>בחירת שותפים: המחקר נמשך, והפרטים משנים את המסקנה</h1><p>בדיקה ממוקדת מ־6 בדצמבר 2026, כחלק מהסקר הקיים. שני המאמרים החדשים כאן פורסמו ב־2026. אין זו סקירה שיטתית חדשה או הוכחת מקוריות.</p>CARDS
<h2>קשרי ציטוט שנבדקו</h2><svg viewBox="0 0 500 260" style="width:100%;max-width:650px" role="img" aria-label="שני מאמרי 2026 מצטטים את מאמר בחירת השותפים מ־2020"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#5479a3"/></marker></defs><path d="M125 95 L235 180 M375 95 L265 180" stroke="#5479a3" stroke-width="3" fill="none" marker-end="url(#arrow)"/><g fill="white" stroke="#5479a3"><rect x="15" y="15" width="220" height="80" rx="8"/><rect x="265" y="15" width="220" height="80" rx="8"/><rect x="140" y="180" width="220" height="65" rx="8"/></g><g font-family="Arial" font-size="19" text-anchor="middle" fill="#162336" direction="ltr"><text x="125" y="47">Policy dynamics</text><text x="125" y="75">May 2026</text><text x="375" y="47">Topology / identity</text><text x="375" y="75">August 2026</text><text x="250" y="207">Partner selection</text><text x="250" y="232">AAAI 2020</text></g></svg><div class="edge"><a href="#topology2026">טופולוגיה ומידע, אוגוסט 2026</a> מצטט את <a href="#choice2020">בחירת שותפים, 2020</a> ברפרנס 10.</div><div class="edge"><a href="#dynamics2026">דינמיקת גרדיאנט, מאי 2026</a> מצטט את <a href="#choice2020">בחירת שותפים, 2020</a> ברפרנס 1.</div><p>אלה קשרי ציטוט שאומתו בטקסטים הראשוניים, לא קווי דמיון מ־Connected Papers ולא מפה ממצה של התחום.</p>
<h2>מה זה משנה בניסוי שלנו?</h2><p>במתקן הקיים, תחזוקה מועילה לתשתית משותפת. בחירת מקבל שירות תהיה שינוי במבנה ההשפעה הפיזית; בחירת שותף ללמידה תהיה מנגנון נוסף. גם מידע על פעולה קודמת וזהות קבועה הם שני דברים שונים. צריך לשנות אותם בנפרד כדי להבין מה מסביר תוצאה.</p>
<p>טבעת שירות קבועה יכולה לבדוק תלות בין רובוטים, אך לא בחירת שותפים שנלמדת. כלל שמחבר מראש משתפי פעולה אינו מתאים כראיה לטענה שהם למדו אותו בעצמם. לא הוספנו כלל כזה, ולא הוספנו תגמול חברתי.</p>
<h2>זמינות קוד ומגבלות השחזור</h2><p>נבדקו README, רישיון MIT וקובץ הגדרות ב<a href="https://github.com/geronest/graph-ipd">מאגר graph-ipd של המחברים</a>. חלק מהפרמטרים מסומנים בו כברירות מחדל של המאגר ולא כערכים שצוינו במאמר. טרם הרצנו שחזור, ואין לייחס לנו את תוצאות המאמר.</p>
<h2>המשך החקירה</h2><p>נוסחה מטריצת בקרות להרחבת שירות ממוקד באותה סביבת תלת־ממד: מי נהנה, מי בוחר אותו, מה רואים, ומי מסוגל לבצע את השירות. יש לאמת שהשירות אפשרי פיזית ושהתועלת האישית נמדדת נכון לפני אימון. התכנון אינו תוצאת ניסוי ואינו שאלת תזה שנבחרה.</p>
<p><a href="sources.json">רשימת מקורות, הנחות וקשרי ציטוט</a> · <a href="../../docs/directed_service_design.md">תכנון הבקרות</a> · <a href="../private_reward_index.html">כל רצף המחקר</a></p></html>'''
    (root/'index.html').write_text(page.replace('CARDS',cards),encoding='utf8')


if __name__=='__main__':main()
