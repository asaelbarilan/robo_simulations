"""Render the complete verified cross-population analysis; never use partial runs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/graph_ipd_cross_population20k_analysis_v1'
data = json.loads((OUT / 'result.json').read_text())
plan_path = ROOT / 'docs/graph_ipd_cross_population20k_protocol.json'
assert data['protocol_sha256'] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
assert not (OUT / 'index.html').exists(), 'Do not overwrite a published report'
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
sections = []
for row, condition in enumerate(['original', 'corrected']):
    result = data['conditions'][condition]
    label = 'קוד המקור' if condition == 'original' else 'שני תיקוני הקוד'
    baseline_values = [[w['metrics']['cooperative_fraction'] for w in result['baselines'][str(i)]] for i in [0, 1]]
    mixtures = [result['mixtures'][key] for key in ['mix_p0_d1', 'mix_p1_d0']]
    values = baseline_values + [[w['metrics']['cooperative_fraction'] for w in mix['worlds']] for mix in mixtures]
    assert all(len(v) == 8 for v in values)
    ax = axes[row, 0]
    ax.bar(range(4), [np.mean(v) for v in values], color=['#597da1', '#81a7c9', '#ad7845', '#c89c73'])
    for j, v in enumerate(values):
        ax.scatter([j] * 8, v, color='black', s=12)
    ax.set(title=condition, ylim=(0, 1), ylabel='Cooperative fraction', xticks=range(4),
           xticklabels=['Source 0', 'Source 1', 'Low1 / High0', 'Low0 / High1'])
    ax.tick_params(axis='x', labelrotation=20)
    sections.append(f'<section><h2>{label}</h2><p>קבוצת המקור 0: {np.mean(values[0]):.1%} שיתוף; קבוצת המקור 1: {np.mean(values[1]):.1%}. שמונת העולמות הם הערכות של אותם מודלים, לא שמונה זרעי אימון.</p>')
    for col, (mix, title) in enumerate(zip(mixtures, ['מזהים 0–15 מאוכלוסייה 1; היתר מאוכלוסייה 0', 'מזהים 0–15 מאוכלוסייה 0; היתר מאוכלוסייה 1']), start=1):
        delta = np.array([p['mean_differences']['private_return'] for p in mix['per_player']])
        assert delta.shape == (32,)
        axes[row, col].bar(range(32), delta, color=['#ad7845'] * 16 + ['#2875b5'] * 16)
        axes[row, col].axhline(0, color='black', linewidth=.8)
        axes[row, col].set(title=['Low1 / High0', 'Low0 / High1'][col-1], xlabel='Player ID',
                           ylabel='Return minus own-source baseline')
        up, down = int((delta > 1e-8).sum()), int((delta < -1e-8).sum())
        cross = [w['cross_origin_selection_fraction'] for w in mix['effects']]
        sections.append(f'<h3>{title}</h3><p>שיתוף: {mix["mean_cooperation"]:.1%}. מפגשים בין אוכלוסיות: {np.mean(cross):.1%} בממוצע, בטווח {min(cross):.1%}–{max(cross):.1%} בין העולמות.</p><p>בהשוואה של כל סוכן לעצמו בקבוצת המקור שלו: {up} שיפרו רווח אישי ממוצע, {down} נפגעו ו־{32-up-down} ללא שינוי. ממוצע ההפרשים: <bdi>{delta.mean():.3f}</bdi>.</p>')
    sections.append('</section>')
fig.tight_layout()
fig.savefig(OUT / 'comparison.png', dpi=160)
plt.close(fig)
page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>התאמה בין אוכלוסיות לומדות</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:1000px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}h3{font-size:20px}img{max-width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}</style><main><h1>האם שיתוף הפעולה נשמר מול שותפים מאימון אחר?</h1><section><p>שתי אוכלוסיות שאומנו בנפרד, כל אחת במשך 20 אלף סבבים. מערבבים חצי מכל אוכלוסייה בשני הכיוונים, כולל רשתות בחירת השותפים, ומשווים גם לכל אוכלוסיית מקור לבדה.</p><p>אין למידה בזמן ההערכה: 1,000 סבבים בכל אחד משמונה עולמות, עם היסטוריות התחלתיות חדשות. נשמרים התגמולים האישיים והחקירה האקראית המקוריים.</p></section>'''
page += ''.join(sections)
page += '''<section><a href="comparison.png"><img src="comparison.png" alt="שיתוף בכל הרכב והפרשי רווח של כל סוכן מול קבוצת המקור שלו"></a><p>כל עמודת רווח משווה אותו סוכן, באותו עולם, עם הקבוצה המקורית שלו ועם הקבוצה המעורבת. היא אינה מודדת עלות של פעולת עזרה יחידה. שחור בגרף השיתוף מייצג עולמות הערכה.</p></section><section><h2>גבולות המסקנה</h2><p>זהו מבחן התאמה בין מדיניות קבועה, לא מבחן הסתגלות של שותפים שממשיכים ללמוד. יש רק שתי אוכלוסיות אימון לכל גרסת קוד, בנקודת אימון מוקדמת. אין כאן הוכחת התכנסות, מניע אלטרואיסטי או הכללה לכל שותף.</p><p>הגישה להיסטוריות המועמדים עדיין גלובלית. זהו משחק מופשט, לא ניסוי רחפנים ללא תקשורת. שיעור השיתוף והרווח הממוצע באוכלוסייה קשורים אלגברית; הם אינם שתי ראיות עצמאיות.</p><a href="result.json">כל נתוני הסוכנים, העולמות ומקורות המשקלים</a> · <a href="../../docs/graph_ipd_cross_population20k_protocol.json">הפרוטוקול שנשמר מראש</a> · <a href="../private_reward_index.html">הדף המרכזי</a></section></main></html>'''
(OUT / 'index.html').write_text(page, encoding='utf-8')
print('Rendered complete cross-population report; visual QA still required')
