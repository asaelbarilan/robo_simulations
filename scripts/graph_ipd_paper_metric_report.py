"""Readable distinction between individual cooperation and mutual cooperation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'examples/graph_ipd_paper_metric200k_v1'
data = json.loads((OUT/'result.json').read_text())
assert not (OUT/'index.html').exists(), 'Do not overwrite published report'
labels = ['Learned / original', 'Learned / corrected', 'Random / original', 'Random / corrected']
keys = ['learned_original', 'learned_corrected', 'random_original', 'random_corrected']
fig, ax = plt.subplots(figsize=(9, 5))
for offset, metric, label, color in [(-.18, 'cooperative_action_fraction', 'Individual C actions', '#307cb4'),
                                     (.18, 'mutual_cooperation', 'Mutual CC encounters', '#d37d20')]:
    bars = ax.bar([i+offset for i in range(4)], [100*data['results'][k][metric] for k in keys],
                  width=.36, label=label, color=color)
    ax.bar_label(bars, fmt='%.2f', fontsize=9, padding=3)
ax.set(xticks=range(4), xticklabels=labels, ylabel='Percent', ylim=(0, 105),
       title='Final 100 training rounds: one population per condition')
ax.legend(); fig.tight_layout(); fig.savefig(OUT/'metrics.png', dpi=160); plt.close(fig)
names = ['בחירת שותפים נלמדת — קוד המקור', 'בחירת שותפים נלמדת — שני תיקוני הקוד',
         'שידוך אקראי באימון — קוד המקור', 'שידוך אקראי באימון — שני תיקוני הקוד']
cards = ''
for key, name in zip(keys, names):
    row = data['results'][key]
    cards += f'<section><h2>{name}</h2><p>מפגשים עם שיתוף הדדי: <strong>{row["mutual_cooperation"]:.2%}</strong></p><p>פעולות משתפות: {row["cooperative_action_fraction"]:.2%}</p></section>'
page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מה בדיוק מודדים כשאומרים שיתוף פעולה?</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}.note{background:#fff1c9}</style><main><h1>פעולה משתפת אינה בהכרח שיתוף פעולה הדדי</h1><section class="note"><strong>תוצאת ביניים מאוכלוסיית אימון אחת בכל תנאי.</strong><p>הנתונים כאן הם ממאה סבבי האימון האחרונים מתוך 200 אלף. אין כאן ממוצע של 20 אימונים כפי שמדווח במאמר, ואין זו הערכת המודלים לאחר הקפאתם.</p></section><section><h2>דוגמה פשוטה</h2><p>אם בכל מפגש סוכן אחד עוזר והשני אינו עוזר, 50% מהפעולות משתפות — אבל 0% מהמפגשים כוללים שיתוף הדדי. שני המדדים תקינים, אך עונים על שאלות שונות.</p><p>המדד באיור 6 במאמר הוא מספר מפגשי שיתוף הדדי חלקי מספר המפגשים. בדוחות הקודמים שלנו הצגנו בעיקר את שיעור הפעולות המשתפות. אין להשוות את שני המספרים כאילו הם אותו מדד.</p></section>'''
page += cards
page += '''<section><a href="metrics.png"><img src="metrics.png" alt="השוואת שיעור פעולות משתפות לשיעור מפגשי שיתוף הדדי בארבעת התנאים"></a><p>כל ארבעת התנאים משתמשים בתגמול אישי בלבד. הבדל בין גרסאות הקוד אינו שינוי במשקל חברתי.</p></section><section><h2>מה עוד חסר לשחזור?</h2><p>האימונים הנוספים עדיין רצים. בדקנו כאן זיכרון באורך חמש ללא מזהה שותף; מאמר המקור בדק שישה תנאי מידע וזיכרון, עם 20 זרעי אימון בכל תנאי. המתאם הסינכרוני שלנו ותיקוני הקוד מתועדים בנפרד. אין להסיק מהמספרים האלה התכנסות, מניע אלטרואיסטי או פעולה ללא תקשורת.</p><p>החישוב בדק את כל 64 אלף רשומות הסוכנים בכל תנאי, את ספירות המפגשים ואת התאמת התשלומים. כל מפגש מופיע אצל שני המשתתפים; הכפילות מתבטלת במונה ובמכנה.</p><p><a href="https://arxiv.org/html/2608.28977v1">מאמר המקור — סעיף 4.2 ואיור 6</a> · <a href="result.json">הנתונים ובדיקות המקור</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'''
(OUT/'index.html').write_text(page, encoding='utf-8')
print('Created paper metric comparison page and chart')
