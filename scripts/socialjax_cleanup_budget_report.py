"""Render all six audited CleanUp runs; do not select successful seeds."""
from pathlib import Path
import json
import html
import numpy as np
from socialjax_cleanup_budget_analysis import analyze, OUT


def main():
    data = analyze()  # Requires complete data and checks raw traces/configs.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    budgets = [800000, 8000000]
    seeds = [30, 31, 32]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    cards = []
    for ax, seed in zip(axes, seeds):
        values = []
        items = []
        for budget in budgets:
            row = next(r for r in data['rows'] if r['seed'] == seed and r['budget'] == budget)
            trained = row['outcomes'][f'trained_{budget}']
            initial = row['outcomes']['initial']
            rr = np.asarray(trained['returns_by_world_and_agent'])
            assert rr.shape == (8, 7)
            values.append(trained['mean_team_return'])
            means = ', '.join(f'{v:.2f}' for v in trained['mean_return_by_agent'])
            items.append(f'<li><b>{budget:,} צעדים:</b> תגמול קבוצתי ממוצע '
                         f'{trained["mean_team_return"]:.2f}, לעומת {initial["mean_team_return"]:.2f} '
                         f'לפני אימון. תגמול חיובי ב־{int((rr.sum(1)>0).sum())} מתוך 8 עולמות. '
                         f'ממוצעי שבעת הסוכנים: <bdi dir="ltr">{means}</bdi>.</li>')
        ax.bar([0, 1], values, color=['#829bb3', '#175a91'])
        ax.set(xticks=[0, 1], xticklabels=['800k', '8M'], title=f'Training seed {seed}',
               ylabel='Mean sum of private returns', xlabel='Environment steps')
        cards.append(f'<section><h2>זרע אימון {seed}</h2><ul>{"".join(items)}</ul></section>')
    maximum = max(r['outcomes'][f'trained_{r["budget"]}']['mean_team_return'] for r in data['rows'])
    axes[0].set_ylim(0, max(1., maximum*1.1))
    fig.tight_layout()
    fig.savefig(OUT/'budget_comparison.png', dpi=160)
    plt.close(fig)
    limitations = ''.join(f'<li dir="ltr">{html.escape(v)}</li>' for v in data['limitations'])
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleanUp — השפעת תקציב האימון</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;border-radius:12px;margin:16px 0}h1{font-size:28px}h2{font-size:23px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}ul{padding-inline-start:24px}li{margin-bottom:12px}</style><main>
<h1>האם יותר אימון עוזר ב־CleanUp?</h1><section><p>שבעה סוכנים עם רשתות נפרדות ותגמול אישי בלבד. השווינו 800 אלף מול 8 מיליון צעדי סביבה, בשלושה זרעי אימון ובאותם שמונה עולמות הערכה. כל שש המדיניות הסופיות נכללות; לא נבחרה מדיניות לפי הצלחת הקבוצה.</p>
<p>אלה אימונים נפרדים מאותו אתחול בכל זוג זרעים. הארכת התקציב משנה גם את לוח הירידה של קצב הלמידה, ולכן זו אינה בדיקה מבודדת של מספר הצעדים בלבד. ההערכה משתמשת בדגימות פעולה נפרדות לכל סוכן; בקרת אקראיות משותפת מדווחת בנפרד.</p></section>'''
    page += ''.join(cards)
    page += '<section><a href="budget_comparison.png"><img src="budget_comparison.png" alt="תגמול קבוצתי בכל אחד משלושת זרעי האימון ושני התקציבים"></a><p>קנה המידה האנכי משותף. כל עמודה מסכמת שמונה עולמות של אימון אחד; אין כאן 24 אימונים עצמאיים.</p></section>'
    page += '<section><h2>מה נבדק ומה נשאר פתוח?</h2><p>אומתו התגמולים האישיים מול המסלולים הגולמיים, היעדר משקלים חברתיים, זהות מסלולי האתחול בין התקציבים ופרמטרי הריצה. תגמול חיובי או פעולת ניקוי אינם כשלעצמם הוכחה לעזרה מועילה: נדרשת גם בקרה שמשנה את אפשרות הניקוי ומודדת את התוצאה.</p><p>זהו שחזור בתקציב ובגודל אצווה מופחתים, ולא שחזור מלא של תוצאות המאמר. אין מכאן עדיין מסקנה על רחפנים תחת איום.</p><ul>' + limitations + '</ul><p><a href="analysis.json">כל הנתונים וההפרשים לכל סוכן</a> · <a href="plan.json">תכנית הניסוי</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (OUT/'analysis.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    (OUT/'index.html').write_text(page, encoding='utf-8')
    print(OUT/'index.html')


if __name__ == '__main__':
    main()
