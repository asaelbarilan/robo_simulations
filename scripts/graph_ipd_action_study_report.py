"""Render the complete declared mechanism study, never partial interventions."""
from pathlib import Path
import html
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'examples/graph_ipd_action_study20k_analysis_v1'


def main():
    # Revalidate raw matched branches before interpreting their summaries.
    subprocess.run([sys.executable, str(ROOT/'scripts/graph_ipd_action_study_analysis.py')],
                   check=True, capture_output=True, text=True)
    data = json.loads((OUT/'result.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names = {'original': 'קוד המקור', 'corrected': 'עם שני תיקוני הקוד'}
    horizons = [1, 10, 100, 1000]
    sections = []
    for condition, group in data['results'].items():
        cases = group['cases']
        assert len(cases) == 32
        assert len({(c['agent'], c['world']) for c in cases}) == 32
        selected = sum(c['policy_selected_help'] for c in cases)
        # Each point is a state/continuation, not an independent training seed.
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), squeeze=False)
        for row, gamma in enumerate([1.0, .99]):
            for col, horizon in enumerate(horizons):
                ax = axes[row, col]
                for chosen, color, marker, label in [
                    (False, '#79899b', 'x', 'Other policy decisions'),
                    (True, '#086b9c', 'o', 'Policy selected C')]:
                    effects = [next(e for e in c['effects'] if e['horizon'] == horizon
                                    and e['gamma'] == gamma)
                               for c in cases if c['policy_selected_help'] == chosen]
                    ax.scatter([e['actor_delta'] for e in effects],
                               [e['others_total_delta'] for e in effects],
                               color=color, marker=marker, alpha=.7, label=label)
                ax.axhline(0, color='#999', lw=.7)
                ax.axvline(0, color='#999', lw=.7)
                ax.set(title=f'{horizon} rounds; gamma={gamma}',
                       xlabel='Actor: C minus D', ylabel='Others total: C minus D')
                if row == col == 0:
                    ax.legend(fontsize=7)
        fig.suptitle(f'{condition}: fixed 20k checkpoint; one continuation per branch')
        fig.tight_layout()
        filename = f'{condition}_effects.png'
        fig.savefig(OUT/filename, dpi=150)
        plt.close(fig)
        cards = []
        for gamma in [1.0, .99]:
            for subset, title in [('all_forced_contrasts', 'כל המצבים שנבדקו'),
                                  ('policy_selected_help', 'מצבים שבהם המדיניות בחרה לעזור')]:
                items = []
                for horizon in horizons:
                    summary = next(s for s in group['summaries'] if s['subset'] == subset
                                   and s['horizon'] == horizon and s['gamma'] == gamma)
                    n = summary['state_count']
                    categories = summary['categories']
                    assert sum(categories.values()) == n
                    mean = summary['mean_actor_delta']
                    mean_text = 'אין מצבים בתת־הקבוצה' if mean is None else f'{mean:+.3f}'
                    costly = categories['costly_to_actor_beneficial_to_others_total']
                    mutual = categories['actor_and_others_total_positive']
                    items.append(f'<li>{horizon} סבבים: עלות למסייע ורווח מצרפי לאחרים ב־{costly}/{n}; '
                                 f'רווח למסייע ולאחרים ב־{mutual}/{n}. '
                                 f'שינוי ממוצע ברווח המסייע: <bdi>{mean_text}</bdi>.</li>')
                cards.append(f'<section><h3>{title} — היוון {gamma}</h3><ul>{"".join(items)}</ul></section>')
        sections.append(f'<section><h2>{names[condition]}</h2><p>{selected} מתוך 32 מצבים '
                        'עמדו בהגדרת בחירת עזרה: הפעולה שנדגמה הייתה שיתוף פעולה וגם '
                        'אומדן הערך שלה היה גבוה משל אי־שיתוף פעולה. יתר המצבים נשמרים בדוח; '
                        'פעולת עזרה שנכפתה על מדיניות אחרת אינה ראיה לעזרה נלמדת.</p>'
                        f'<a href="{filename}"><img src="{filename}" alt="השפעת עזרה לפי אופק וזמן היוון"></a>'
                        '<p>כל נקודה היא מצב והמשך מדגמי אחד. נקודות חופפות יכולות להסתיר זו את זו. '
                        'לכל לוח קנה מידה משלו; פתיחת התמונה מאפשרת להגדיל אותה.</p></section>'
                        + ''.join(cards))
    limits = ''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limitations'])
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>המחיר וההחזר של עזרה</title>
<style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f2f5fa;color:#182738;font:18px/1.8 Arial}main{max-width:1000px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:24px}h3{font-size:20px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}li{margin-bottom:12px}ul{padding-inline-start:24px}</style><main>
<h1>מתי עזרה עולה לסוכן, ומתי היא חוזרת אליו?</h1><section><p>בדיקת מנגנון במשחק חוזר: אוכלוסייה מאומנת אחת בכל גרסת קוד, שמונה זהויות קבועות וארבעה עולמות. אלה 32 מצבים בכל גרסה, ולא 32 אימונים עצמאיים.</p>
<p>אחרי מאה סבבים זהים, החלפנו פעולה אחת בסבב 101: עזרה מול אי־עזרה. מיידית, עזרה עולה למסייע 0.1 ומוסיפה לשותף 0.5 — זה חלק מחוקי המשחק. מה שאינו מוכתב הוא השינוי ברווח המצטבר בהמשך. המדיניות נשארת קבועה אך הפעולות מגיבות למצבים החדשים.</p>
<p>הפרשים חיוביים פירושם שהענף שבו הייתה עזרה הניב יותר מהענף ללא עזרה. רווח מצרפי לאחרים אינו אומר שכל אחד מהם הרוויח. מצבים שבהם הסימנים אחרים או שהאפקט אפס אינם נספרים באחת משתי הקטגוריות המודגשות.</p></section>'''
    page += ''.join(sections)
    page += '<section><h2>מה עדיין אי אפשר להסיק?</h2><p>לכל מצב יש המשך מדגמי אחד לכל פעולה. לכן סימן ההפרש אינו אומדן אמין לתוחלת, ואינו מוכיח הקרבה יציבה או העדפה אלטרואיסטית פנימית. המבחן הבא הנדרש הוא מספר המשכים מאותו מצב, ואחריו אימונים עצמאיים נוספים.</p><ul>' + limits + '</ul><p><a href="result.json">כל המצבים והתגמולים האישיים</a> · <a href="../../docs/graph_ipd_action_study20k_protocol.json">הפרוטוקול שנקבע מראש</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (OUT/'index.html').write_text(page, encoding='utf-8')
    print(OUT/'index.html')


if __name__ == '__main__':
    main()
