from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'examples/graph_ipd_policy_probe5000_v1';d=json.loads((out/'result.json').read_text())
fig,axes=plt.subplots(2,1,figsize=(10,10))
for ax,name,title in zip(axes,['original5000','corrected5000'],['Original code, round5000','Both corrections, round5000']):
 r=d['results'][name];order=sorted(range(32),key=lambda i:(r['history_cooperation_counts'][i],r['history_labels'][i]))
 m=np.array([a['pC_by_history'] for a in r['actors']])[:,order]
 im=ax.imshow(m,vmin=0,vmax=1,aspect='auto',cmap='viridis');ax.set_title(title)
 ax.set_xticks(range(32));ax.set_xticklabels([r['history_labels'][i].replace('_','') for i in order],rotation=90,fontsize=6)
 ax.set_yticks(range(32));ax.set_yticklabels(range(32),fontsize=6);ax.set_ylabel('Player ID');ax.set_xlabel('Candidate action history (oldest to newest)')
 fig.colorbar(im,ax=ax,label='P(cooperate), including stored epsilon')
fig.tight_layout();fig.savefig(out/'history_response.png',dpi=160)
sections=''
for name,title in [('original1000','המקור לאחר 1,000 סבבים'),('original5000','המקור לאחר 5,000 סבבים'),('corrected5000','שני התיקונים לאחר 5,000 סבבים')]:
 r=d['results'][name];c=r['category_counts']
 sections+=f'''<section><h2>{title}</h2><ul><li>{c['always_greedy_C']} שחקנים בוחרים לשתף בכל ההיסטוריות.</li><li>{c['always_greedy_D']} בוחרים לא לשתף בכל ההיסטוריות.</li><li>{c['history_conditional']} משנים את הבחירה בהתאם להיסטוריה.</li></ul><p>הספירה מתייחסת לפעולה עם ערך Q הגבוה ביותר, ללא החקירה האקראית. בהפעלה נשמרת הסתברות החקירה של המודל.</p><p>במאגר אבחוני של 15 מועמדים בעלי חמש פעולות שיתוף ו־16 בעלי חמש פעולות אי־שיתוף, ההסתברות הממוצעת לבחור בקבוצה הראשונה היא {r['selector_C_mass_mean']:.4%}. בחירה אחידה הייתה נותנת {15/31:.2%}.</p></section>'''
(out/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>למה המדיניות מגיבה?</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:900px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}.note{{background:#fff0c2}}</style><main><h1>שיתוף פעולה קבוצתי אינו אומר שכל שחקן משתף</h1><section class="note"><b>בדיקת מדיניות שמורה, בזרע אימון אחד. זו בדיקת תגובות לקלטים, לא בדיקת תועלת או מניעים.</b><p>ללא מזהה שותף ובהיסטוריה באורך חמש, קיימות 32 היסטוריות בינאריות אפשריות. נבדקו כולן, וקידודן הושווה למקודד המקורי. המדיניות לא עודכנה.</p></section>{sections}<section><h2>התגובה לכל היסטוריה</h2><img src="history_response.png" alt="הסתברות שיתוף של כל שחקן בכל היסטוריה אפשרית"><p><a href="history_response.png">פתיחה בגודל מלא</a></p><p>ההיסטוריה היא הייצוג שהמאמר מספק לשחקן על השותף. בקוד שנבדק, היסטוריית הפעולות נשמרת מהמפגשים שהשותף יזם, ולא מכל המפגשים שבהם השתתף.</p></section><section><h2>איך מפרשים בזהירות?</h2><p>השיעור הקבוצתי סופר פעולות, לא אנשים: שחקן שנבחר פעמים רבות תורם יותר פעולות לממוצע. לכן שיעור שיתוף גבוה יכול להופיע גם כאשר שחקנים רבים אינם משתפים ברוב החלטותיהם.</p><p>עדיין צריך למדוד מי נבחר, מי מרוויח ומי נושא בעלות. העדפת מועמד עם עבר משתף אינה הוכחה שהבורר עצמו אלטרואיסטי. גם מדיניות שמשנה פעולה לפי היסטוריה אינה בהכרח הדדיות מועילה; צריך לבדוק את כיוון התגובה ואת התוצאות.</p><p>מאגר המועמדים האבחוני מלאכותי. אין לפרש את ההסתברות בו כתדירות בחירה שנמדדה במשחק האמיתי. מספרי הסוכנים אינם חזרות אימון עצמאיות.</p><p><a href="result.json">כל תגובות הרשתות וטביעות האצבע</a> · <a href="../graph_ipd_milestone5000_v1/index.html">עקומת האימון</a></p></section></main></html>''',encoding='utf-8')
print('Rendered exhaustive history-probe report')
