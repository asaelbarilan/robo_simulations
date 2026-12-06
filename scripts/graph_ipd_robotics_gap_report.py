"""Source-grounded transfer audit; this is a research plan, not a result."""
from pathlib import Path
import hashlib, json, html
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'research/external/graph_ipd'
OUT=ROOT/'examples/graph_ipd_robotics_gap_v1'
checks=[
 (SOURCE/'bin/train_ray.py','states_for_op = np.array(ray.get(states_remote))','Global histories gathered before decisions'),
 (SOURCE/'models/ray/sac.py','probs = self(state[cand_agents]).reshape(-1).numpy()','Selector scores candidate histories'),
 (ROOT/'src/uavsim/directed_facility.py','need=min(2,int(w.dirt[j]//2))','Facility reads every eligible recipient load'),
 (ROOT/'src/uavsim/directed_history.py','self.last=np.full(n,3,dtype=int)','Facility memory stores own last action'),
]
evidence=[]
for path,needle,claim in checks:
 text=path.read_text(encoding='utf-8');assert needle in text
 evidence.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),line=text[:text.index(needle)].count('\n')+1,excerpt=needle,claim=claim))
cards=[
 ('מה כבר נמצא?', 'במשחק החוזר, בחירת שותפים שנלמדה מתוך תגמול אישי שיפרה את התוצאות של אוכלוסיות קפואות שנבדקו. עדיין נבדק זרע אימון אחד בכל מסלול. זו ראיה לשיתוף פעולה משתלם, לא להעדפה אלטרואיסטית פנימית.'),
 ('מידע: ללא מזהה אינו ללא תקשורת', 'במשחק המקורי כל בורר מקבל את היסטוריית חמש הפעולות האחרונות של כל מועמד. גם השחקן מקבל את היסטוריית היריב שנבחר. אין מזהה בקלט הרשת, אך הסימולטור יודע לשייך כל היסטוריה לסוכן פיזי. אין כאן חישה מקומית או הסתרה מאחורי קירות.'),
 ('גם הסביבה הרובוטית הקיימת משתמשת בחיישנים אידאליים', 'במשימת השירות המכוון, קוד ההחלטה קורא את העומס של כל מקבל שירות אפשרי ואת המרחק אליו. הזיכרון הקיים מתאר בעיקר את הפעולה הקודמת של הסוכן ואת השינוי בעומס שלו; הוא אינו זיכרון של מפגשים עם שותפים. לכן אין להסיק שהמערכת כבר לומדת מוניטין או הדדיות אישית.'),
 ('בחירת שותף אינה זהה לבחירת מקבל עזרה', 'במשחק, הזמנה יוצרת מפגש מתגמל לשני המשתתפים. במשימת השירות, המשרת משלם זמן ועלות, והמקבל אינו מחזיר עזרה באותו צעד. העברה ישירה של בורר השותפים למשימת שירות עלולה לשנות את המנגנון הכלכלי. צריך למדוד האם שירות היום יוצר הזדמנות אישית בעתיד, בלי להוסיף החזר מתוכנת.'),
 ('קיבולת וזמן הם חלק מהמשחק', 'במשחק המקורי כל סוכן יוזם מפגש אחד בסבב ויכול לקבל הזמנות רבות באותו סבב. במערכת פיזית זמן נסיעה ושירות מונע ביצוע משימה אחרת במקביל. הגבלת מספר מפגשים, זמני המתנה ואפשרות לסרב הם שינויי משימה שיש לבדוק בנפרד; אין להניח שהתוצאה נשמרת.'),
 ('מה בודקת בקרת הערבוב?', 'הבקרה מחליפה בין היסטוריות המועמדים בזמן ההערכה בלבד. עבור הבורר המקורי ללא מזהים, ערבוב אחיד נותן לכל מועמד הסתברות בחירה ממוצעת אחידה. לכן זו בדיקת תקינות ותלות במידע, ולא ראיה מדעית נוספת ועצמאית מעבר לבחירת שותפים אקראית. היא אינה בודקת למידה עם חישה מוגבלת.'),
 ('סדר הבדיקות הבא', 'ראשית: להשלים נקודות שמירה קבועות וזרעי אימון נוספים של השחזור. לאחר מכן: לאמן גם בסיס עם שותפים אקראיים, ולהפריד בין שינוי מנגנון המפגש לבין שינוי המידע. בהעברה הרובוטית: להתחיל מתצפית מקומית וזיכרון מפגשים, בלי תגמול חברתי, בלי שותף מתוכנת להחזיר עזרה ובלי בחירת מדיניות לפי הצלחה קבוצתית.'),
 ('איך ניתן יהיה להפריך את הכיוון?', 'אם היתרון נעלם עם מגבלות קיבולת, ייתכן שהוא נשען על ריבוי הזמנות שאינו אפשרי פיזית. אם נדרש מידע גלובלי, טרם נפתרה משימת הרחפנים ללא תקשורת. אם עזרה אינה משפרת את התשואה האישית גם לאחר למידה מספקת, ייתכן שאין במשימה תמריץ אישי יציב לעזרה; אין לתקן זאת באמצעות בונוס חברתי ואז לקרוא לתוצאה הופעה עצמאית.'),
]
OUT.mkdir(exist_ok=True)
data=dict(status='Source-grounded transfer audit; no new behavioral result',evidence=evidence,distinctions=cards,goal_status='active',limitations=['No physical flight or local-sensing training validated','No thesis or novelty selected','Further experiments are proposed, not completed'])
(OUT/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
sections=''.join('<section><h2>'+html.escape(title)+'</h2><p>'+html.escape(body)+'</p></section>' for title,body in cards)
(OUT/'index.html').write_text('''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מהמשחק לרובוטים: מה עדיין חסר?</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}main{max-width:850px;margin:auto;padding:18px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}a{color:#0755a0;overflow-wrap:anywhere}</style><main><h1>מהמשחק החוזר לרובוטים: מה עדיין חסר?</h1><p>בדיקת קוד והבחנה בין תוצאות קיימות לבין ניסויים שטרם בוצעו. אין כאן בחירת שאלת תזה.</p>'''+sections+'''<section><h2>ראיות וקישורים</h2><p><a href="result.json">קטעי הקוד, מספרי השורות וטביעות האצבע שנבדקו</a></p><p><a href="../graph_ipd_eval5000_comparison_v1/index.html">התוצאות בנקודת 5,000 סבבים</a> · <a href="../graph_ipd_policy_probe5000_v1/index.html">אבחון המדיניות</a> · <a href="../../docs/graph_ipd_information_control_protocol.json">פרוטוקול בקרת המידע</a></p></section></main></html>''',encoding='utf-8')
print('Wrote source-grounded robotics transfer audit; four excerpts verified')
