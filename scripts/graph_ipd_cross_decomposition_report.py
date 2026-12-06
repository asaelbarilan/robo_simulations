"""Present the exact accounting without calling it a causal mechanism."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/graph_ipd_cross_return_decomposition_v1'
data=json.loads((OUT/'result.json').read_text())
assert not (OUT/'index.html').exists()
page='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מדוע השתנה הרווח עם שותפים חדשים?</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:850px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}a{color:#07549a;overflow-wrap:anywhere}bdi{white-space:nowrap}</style><main><h1>האם הרווח השתנה רק בגלל מספר המפגשים?</h1><section><p><strong>לא רק.</strong> בגרסה המתוקנת, בהרכב אחד 26 סוכנים נפגעו גם בתשלום הממוצע למפגש; בהרכב המשלים 28 השתפרו גם במדד זה. לכן ספירת מפגשים לבדה אינה מתארת את השינוי.</p><p>זהו ניתוח משלים של ניסוי ערבוב השותפים שכבר הושלם, לא ניסוי חדש. אותו סוכן מושווה לעצמו בקבוצת המקור, באותו עולם הערכה.</p></section><section><h2>החשבון</h2><p>הרווח האישי הוא מספר המפגשים כפול התשלום הממוצע למפגש. התשלום למפגש הוא ‎−0.2, פחות 0.1 כפול שיעור העזרה שהסוכן נותן, ועוד 0.5 כפול שיעור העזרה שהוא מקבל.</p><p>פירקנו את שינוי הרווח לשלושה איברים שסכומם שווה בדיוק לשינוי שנמדד. הפירוק חושב לכל סוכן ולכל עולם ורק אחר כך מוצע. זהו פירוק חשבונאי סימטרי; הוא אינו מזהה השפעות סיבתיות נפרדות.</p></section>'''
for condition, cases in data['results'].items():
    for name, result in cases.items():
        label=('קוד המקור' if condition=='original' else 'שני תיקוני הקוד')+' — '+('מזהים 0–15 מאוכלוסייה 1' if name=='mix_p0_d1' else 'מזהים 0–15 מאוכלוסייה 0')
        m=result['means']
        page+=f'<section><h2>{label}</h2><p>תרומת השינוי במספר המפגשים: <bdi>{m["interaction_count"]:+.2f}</bdi></p><p>תרומת השינוי בעלות העזרה שהסוכן נותן: <bdi>{m["own_cooperation_cost"]:+.2f}</bdi></p><p>תרומת השינוי בעזרה שהסוכן מקבל: <bdi>{m["received_cooperation_benefit"]:+.2f}</bdi></p><p><strong>סך השינוי ברווח אישי ממוצע: <bdi>{m["private_return_delta"]:+.2f}</bdi></strong></p><p>בתשלום למפגש: {result["players_positive_payoff_rate"]} השתפרו ו־{result["players_negative_payoff_rate"]} נפגעו, לפי ממוצע שמונת העולמות לכל סוכן.</p></section>'
page+='''<section><h2>איך לפרש את הסימנים?</h2><p>איבר חיובי של עלות העזרה משמעו שהסוכן חסך עלות באמצעות פחות עזרה, לא שהוא עזר יותר. יותר מפגשים אינם בהכרח טובים כשהתשלום הממוצע שלילי.</p><p>הסכומים הם ממוצעים על סוכנים, ולא אחוזים או רווח של קבוצה שלמה. קבוצת ההשוואה מורכבת מחצאים של שתי אוכלוסיות מקור; לכן מספר המפגשים הכולל שלה אינו חייב להשתוות למספר המפגשים בקבוצה המעורבת. אין כאן סוכנים שאבדו.</p><p>עדיין מדובר בשתי אוכלוסיות בלבד בנקודת 20 אלף סבבי אימון, עם משקלים קבועים ומידע גלובלי. קבלת יותר עזרה אינה מוכיחה הדדיות, הקרבה או מניע פנימי. יש צורך בהתערבויות נפרדות כדי לבחון סיבתיות.</p><a href="result.json">כל 1,024 ההשוואות והנוסחה</a> · <a href="../graph_ipd_cross_population20k_analysis_v1/index.html">ניסוי ערבוב השותפים</a> · <a href="../private_reward_index.html">הדף המרכזי</a></section></main></html>'''
(OUT/'index.html').write_text(page,encoding='utf-8')
print('Rendered descriptive return decomposition')
