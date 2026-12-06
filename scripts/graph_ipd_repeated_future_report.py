"""Render only the fully validated, fixed repeated-future study."""
from pathlib import Path
import html
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/graph_ipd_repeated_future_analysis_v1'


def main():
    # Missing final manifests deliberately prevent publication of partial results.
    subprocess.run([sys.executable, str(ROOT / 'scripts/graph_ipd_repeated_future_analysis.py')], check=True)
    data = json.loads((OUT / 'result.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sections = []
    names = {'original': 'קוד המקור', 'corrected': 'עם שני תיקוני הקוד'}
    for condition, states in data['conditions'].items():
        assert len(states) == 32
        for gamma in [1.0, .99]:
            fig, axes = plt.subplots(4, 2, figsize=(12, 18))
            cards = []
            for row, horizon in enumerate([1, 10, 100, 1000]):
                chosen = []
                for index, state in enumerate(states):
                    summary = next(s for s in state['summaries'] if s['horizon'] == horizon and s['gamma'] == gamma)
                    stats = summary['statistics']
                    color = '#086b9c' if state['policy_selected_help'] else '#8b9198'
                    for col, key in enumerate(['actor_delta', 'others_total_delta']):
                        v = stats[key]
                        assert len(v['values']) == 8
                        axes[row, col].errorbar(index, v['mean'], yerr=v['monte_carlo_se'],
                                               fmt='o', color=color, capsize=2, markersize=4)
                    if state['policy_selected_help']:
                        chosen.append(stats)
                for col, label in enumerate(['Actor', 'Others total']):
                    axes[row, col].axhline(0, color='#555', linewidth=.8)
                    axes[row, col].set(title=f'{label}: {horizon} rounds', xlabel='Fixed state index', ylabel='C minus D; mean +/- 1 MCSE')
                costly = sum(s['actor_delta']['mean'] < 0 and s['others_total_delta']['mean'] > 0 for s in chosen)
                mutual = sum(s['actor_delta']['mean'] > 0 and s['others_total_delta']['mean'] > 0 for s in chosen)
                cards.append(f'<li>{horizon} סבבים: מתוך {len(chosen)} מצבים שבהם המדיניות בחרה לעזור, '
                             f'ב־{costly} ממוצע ההפרש שלילי למסייע וחיובי לאחרים; ב־{mutual} הוא חיובי לשניהם. '
                             'זו ספירה לפי סימן הממוצע המדגמי, ללא הכרעה מובהקת על תוחלת.</li>')
            fig.suptitle(f'{condition}; gamma={gamma}; 8 paired futures per state\nBlue: policy selected C; gray: other decisions')
            fig.tight_layout(rect=(0, 0, 1, .97))
            image = f'{condition}_gamma{gamma}.png'
            fig.savefig(OUT / image, dpi=140)
            plt.close(fig)
            sections.append(f'<section><h2>{names[condition]} — היוון {gamma}</h2><ul>{"".join(cards)}</ul>'
                            f'<a href="{image}"><img src="{image}" alt="השפעת עזרה: ממוצע ושגיאת מונטה קרלו לכל מצב"></a></section>')
    limits = ''.join(f'<li dir="ltr">{html.escape(str(s))}</li>' for s in data['limits'])
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה לאורך המשכים חוזרים</title>
<style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f2f5fa;color:#182738;font:18px/1.8 Arial}main{max-width:1000px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}li{margin-bottom:12px}ul{padding-inline-start:24px}</style><main>
<h1>האם העזרה משתלמת מעבר להמשך מקרי אחד?</h1><section>
<p>בדקנו 32 מצבים בכל גרסת קוד, עם שמונה המשכים מזווגים לכל מצב: עזרה מול אי־עזרה. בסך הכול 1,024 ענפים. כל גרסה משתמשת באוכלוסיית אימון אחת בלבד, בנקודת 20 אלף סבבים. המצבים אינם זרעי אימון עצמאיים.</p>
<p>ההתערבות מחליפה פעולה אחת בסבב 101. האקראיות החדשה מתחילה בסבב 102; ההיסטוריה עד סוף סבב ההתערבות נשמרת לכל פעולה. משקלי המדיניות אינם משתנים, אך הסוכנים מגיבים למצבים החדשים. אין כאן למידה נוספת של השותפים.</p>
<p>כחול מציין מצבים שבהם המדיניות המקורית דגמה עזרה וגם העריכה אותה כעדיפה. אפור מציין החלטות אחרות. נקודה היא ממוצע שמונה הפרשים; הקו הוא שגיאת מונטה קרלו אחת (סטיית התקן חלקי שורש שמונה), ולא רווח סמך או מבחן מובהקות. לכל לוח קנה מידה משלו. המספר בציר מזהה מצב ברשימת הנתונים.</p>
<p>רווח לאחרים הוא סכום: הוא אינו מבטיח שכל האחרים הרוויחו. שמונה המשכים עדיין עלולים לא להספיק לקביעת סימן התוחלת; אין לפרש סימן של ממוצע קטן כהקרבה מוכחת.</p></section>'''
    page += ''.join(sections)
    page += '<section><h2>גבולות המסקנה</h2><p>גם הפסד אישי שנשמר בהמשכים אינו מוכיח העדפה אלטרואיסטית פנימית: הוא עשוי לנבוע משגיאת הערכת ערך, ממדיניות שלא התכנסה או מאופק הבדיקה. יש צורך באימונים עצמאיים, בבדיקת יציבות ובהעברה לתנאי מידע מקומיים ולרובוטים.</p><ul>' + limits + '</ul><p><a href="result.json">כל המצבים, ההמשכים והסטטיסטיקות</a> · <a href="../../docs/graph_ipd_repeated_future_protocol.json">הפרוטוקול</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    print(OUT / 'index.html')


if __name__ == '__main__':
    main()
