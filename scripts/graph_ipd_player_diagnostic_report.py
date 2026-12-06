"""Render the saved exhaustive player diagnostic, without running policies."""
from pathlib import Path
import argparse
import hashlib
import json

p = argparse.ArgumentParser()
p.add_argument('--round', type=int, required=True)
args = p.parse_args()
out = Path(__file__).resolve().parents[1] / f'examples/graph_ipd_player_probe{args.round}_v1'
source = out / 'result.json'
d = json.loads(source.read_text())
m = json.loads((out / 'response_monotonicity.json').read_text())
assert d['training_round'] == m['training_round'] == args.round
assert m['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
assert not (out / 'index.html').exists(), 'Do not overwrite published reports'
labels = {'learned_original': 'בחירת שותפים באימון — מקור',
          'learned_corrected': 'בחירת שותפים באימון — מתוקן',
          'random_original': 'שידוך אקראי באימון — מקור',
          'random_corrected': 'שידוך אקראי באימון — מתוקן'}
sections = []
for key, label in labels.items():
    r = d['results'][key]
    c = r['category_counts']
    v = m['results'][key]
    assert sum(c.values()) == 32
    assert len(r['actors']) == 32
    assert all(abs(a['epsilon'] - .05) < 1e-6 for a in r['actors'])
    sections.append(f'''<section><h2>{label}</h2>
<p>תמיד מעדיפים שיתוף: {c['always_greedy_C']}; תמיד מעדיפים אי־שיתוף: {c['always_greedy_D']}; הפעולה המועדפת משתנה לפי ההיסטוריה: {c['history_conditional']}.</p>
<p>בהחלפת פעולה אחת בהיסטוריה מאי־שיתוף לשיתוף: {v['categories']['only_positive']} שחקנים מגיבים בכיוון חיובי בלבד, {v['categories']['only_negative']} בשלילי בלבד, {v['categories']['mixed']} בשני הכיוונים ו־{v['categories']['constant']} אינם משנים את הפעולה המועדפת.</p>
<p>מתוך 2,560 השוואות קלט באוכלוסייה: {v['upward_edges']} מגבירות שיתוף, {v['downward_edges']} מפחיתות ו־{v['unchanged_edges']} ללא שינוי.</p></section>''')
page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>אבחון תגובות להיסטוריית שותף</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:900px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}a{color:#07549a;overflow-wrap:anywhere}</style><main>'''
page += f'''<h1>מה המדיניות למדה אחרי {args.round:,} סבבים?</h1><section><p>כל אחד מ־32 השחקנים בכל אוכלוסייה נבדק מול כל 32 ההיסטוריות האפשריות של חמש פעולות שותף. אין מזהה שותף ואין עדכון משקלים בבדיקה.</p><p>״מעדיף״ מתייחס לפעולה בעלת אומדן הערך הגבוה יותר. נשמרת חקירה אקראית של 5%, ולכן גם מי שתמיד מעדיף אי־שיתוף בוחר בשיתוף בהסתברות 2.5%. בחירת השותפים אינה מופעלת בבדיקת הקלט הזו.</p></section>'''
page += ''.join(sections)
page += '''<section><h2>מה אפשר להסיק?</h2><p>זו בדיקה של כלל התגובה שנלמד, לא הוכחה להדדיות לאורך זמן, להקרבה או למניע אלטרואיסטי. מצבי הקלט אינם משוקללים לפי שכיחותם בפועל במשחק.</p><p>יש אוכלוסיית אימון אחת לכל תנאי. השוואות הקלט ונקודות האימון אינן חזרות אימון עצמאיות. ניסוי ההמשכים החוזרים משתמש במודלים של 20 אלף סבבים; אין להסביר אותו ישירות באמצעות המדיניות של 200 אלף.</p><a href="result.json">פעולות, ערכים והסתברויות</a> · <a href="response_monotonicity.json">כל השוואות ההיסטוריה</a> · <a href="../private_reward_index.html">הדף המרכזי</a></section></main></html>'''
(out / 'index.html').write_text(page, encoding='utf-8')
print('Saved diagnostic report; source hash and all population counts verified')
