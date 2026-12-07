"""Render the completed 18-population audit; never publish partial training data."""
from pathlib import Path
import hashlib
import html
import json
import math
import statistics

from graph_ipd_all_seeds_audit import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/graph_ipd_all_seeds_audit_v1'
NAMES = {
    'history1_original': 'קוד המקור: היסטוריה באורך 1',
    'history5_original': 'קוד המקור: היסטוריה באורך 5',
    'history10_original': 'קוד המקור: היסטוריה באורך 10',
    'history5_corrected': 'היסטוריה 5 עם תיקוני הקוד',
    'random_original': 'שותפים אקראיים באימון: קוד המקור',
    'random_corrected': 'שותפים אקראיים באימון: קוד מתוקן',
}


def load_complete():
    # Check completion before opening any outcome or creating an artifact.
    for folder in CONDITIONS.values():
        source = ROOT / 'examples' / folder
        progress = json.loads((source / 'progress.json').read_text())
        if progress.get('status') != 'completed' or not (source / 'result.json').exists():
            raise SystemExit('Not ready: every declared training batch must complete first.')
    if not (OUT / 'result.json').exists():
        raise SystemExit('Run graph_ipd_all_seeds_audit.py before rendering.')
    data = json.loads((OUT / 'result.json').read_text())
    assert set(data['conditions']) == set(CONDITIONS)
    for key, entry in data['conditions'].items():
        rows = entry['populations']
        assert [r['repetition'] for r in rows] == [0, 1, 2]
        expected = ROOT / 'examples' / CONDITIONS[key] / 'summary_agent_raw.gz'
        digest = hashlib.sha256(expected.read_bytes()).hexdigest()
        for row in rows:
            assert (ROOT / row['source']).resolve() == expected.resolve()
            assert row['source_sha256'] == digest
            assert row['completed_rounds'] == 200000 and row['window_rounds'] == 100
        for metric in ['mutual_cooperation', 'cooperative_action_fraction']:
            values = [row[metric] for row in rows]
            assert all(0 <= x <= 1 for x in values)
            summary = entry['summary'][metric]
            assert values == summary['values']
            assert math.isclose(statistics.mean(values), summary['mean'], abs_tol=1e-12)
            assert math.isclose(statistics.stdev(values) / math.sqrt(3), summary['standard_error'], abs_tol=1e-12)
    return data


def main():
    data = load_complete()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = ['H1 source', 'H5 source', 'H10 source', 'H5 corrected', 'Random source', 'Random corrected']
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, metric, title in zip(axes,
            ['mutual_cooperation', 'cooperative_action_fraction'],
            ['Mutual CC encounters', 'Cooperative C actions']):
        for i, entry in enumerate(data['conditions'][k] for k in CONDITIONS):
            stats = entry['summary'][metric]
            ax.scatter([i-.10, i, i+.10], [100*x for x in stats['values']], color='#2875ac', zorder=3)
            ax.errorbar(i, 100*stats['mean'], yerr=100*stats['standard_error'],
                        fmt='_', color='#a84215', capsize=5, markersize=15)
        ax.set(title=title, ylabel='Percent', ylim=(-3, 103))
        ax.grid(axis='y', alpha=.2)
    axes[-1].set_xticks(range(6), labels, rotation=20)
    fig.suptitle('Final 100 training rounds at 200,000 rounds\nDots: all 3 population seeds; orange: mean +/- 1 SE')
    fig.tight_layout()
    fig.savefig(OUT / 'all_seeds.png', dpi=160)
    plt.close(fig)

    cards = []
    for key, entry in data['conditions'].items():
        parts = []
        for metric, title in [('mutual_cooperation', 'מפגשים שבהם שני הצדדים שיתפו פעולה'),
                              ('cooperative_action_fraction', 'פעולות משתפות מתוך כלל הפעולות')]:
            stats = entry['summary'][metric]
            rows = ''.join(f'<li>זרע {i}: <bdi>{100*x:.2f}%</bdi></li>' for i, x in enumerate(stats['values']))
            parts.append(f'<h3>{title}</h3><p>ממוצע ± שגיאת תקן אחת: <bdi>{100*stats["mean"]:.2f} ± {100*stats["standard_error"]:.2f}</bdi> נקודות אחוז</p><ul>{rows}</ul>')
        cards.append(f'<section><h2>{NAMES[key]}</h2>{"".join(parts)}</section>')
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>כל זרעי האימון במשחק החוזר</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f3f6fb;color:#182536;font:18px/1.8 Arial;margin:0}main{max-width:950px;margin:auto;padding:16px}section{background:white;border:1px solid #cad3df;border-radius:12px;padding:18px;margin:16px 0}h1{font-size:28px}h2{font-size:23px}h3{font-size:19px}img{max-width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}</style><main><h1>המשחק החוזר: כל 18 אוכלוסיות האימון</h1><section><p>שישה תנאים, שלושה זרעים בכל תנאי, 200 אלף סבבים בכל אימון. כל הזרעים מוצגים, ללא בחירת הזרע הטוב ביותר. יחידת החזרה היא אוכלוסיית אימון; 32 השחקנים אינם 32 חזרות בלתי תלויות.</p><p>המדד הראשי הוא שיעור המפגשים שבהם שני השחקנים בחרו לשתף פעולה, במאה סבבי האימון האחרונים. שיעור הפעולות המשתפות הוא מדד אחר ומוצג בנפרד. אלה תוצאות בזמן אימון, לא הערכה של מדיניות קבועה.</p><p>להשפעת אורך ההיסטוריה משווים רק את תנאי קוד המקור באורכים 1, 5 ו־10. תיקוני הקוד ובחירת שותפים אקראית הם התערבויות נפרדות. שלושה זרעים אינם שחזור של ממוצע 20 הזרעים במאמר, ושגיאת תקן אחת אינה רווח סמך של 95%.</p></section><section><a href="all_seeds.png"><img src="all_seeds.png" alt="כל זרעי האימון בששת התנאים, עם ממוצעים ושגיאות תקן"></a></section>'''
    page += ''.join(cards)
    page += '<section><h2>גבולות הפירוש</h2><p>התגמול אישי בלבד, אך היסטוריות המועמדים זמינות באופן גלובלי. שיתוף פעולה במשחק אינו מוכיח העדפה אלטרואיסטית פנימית או הצלחה של רחפנים ללא תקשורת. טרם שוחזרו תנאי הזהות ומגוון טופולוגיות הרשת.</p><ul>'
    page += ''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limits'])
    page += '</ul><p><a href="result.json">הנתונים, חתימות המקורות וכל הזרעים</a> · <a href="https://arxiv.org/html/2608.28977v1">המאמר</a> · <a href="../private_reward_index.html">דף המחקר</a></p></section></main></html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    print('Complete-data report created; visual QA remains required.')


if __name__ == '__main__':
    main()
