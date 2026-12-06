"""Audit all declared runs before rendering optimizer-budget sensitivity."""
from pathlib import Path
import hashlib
import html
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/anchor_optimizer_budget_v1'
sys.path.insert(0, str(ROOT / 'src'))
from uavsim.exploration import ExplorationConfig, ExplorationModel


def main():
    assert (OUT / 'result.json').exists(), 'All 18 runs must complete before reporting'
    data = json.loads((OUT / 'result.json').read_text())
    plan = json.loads((OUT / 'plan.json').read_text())
    progress = json.loads((OUT / 'progress.json').read_text())
    assert progress['status'] == 'completed' and progress['completed'] == 18
    assert hashlib.sha256((ROOT / 'src/uavsim/exploration.py').read_bytes()).hexdigest() == plan['module_sha256']
    rows = data['rows']
    expected = {(b, s, m) for b in plan['iterations'] for s in plan['seeds'] for m in plan['modes']}
    assert len(rows) == 18 and {(r['iterations'], r['seed'], r['mode']) for r in rows} == expected
    model = ExplorationModel(ExplorationConfig(**plan['config']))
    keys = ['mean_uncertainty', 'raw_executed_exposure', 'value_weighted_exposure', 'minimum_executed_pairwise_distance']
    names = ['אי־ודאות ממוצעת', 'חשיפה מצטברת', 'חשיפה משוקללת בערכי הרובוטים', 'מרחק מזערי בין רובוטים']
    english = ['Mean uncertainty', 'Raw exposure', 'Value-weighted exposure', 'Minimum separation']
    for row in rows:
        raw = json.loads((OUT / f'iterations{row["iterations"]}_{row["mode"]}_{row["seed"]}.json').read_text())
        assert raw == row
        paths = np.asarray(row['paths'])
        assert paths.shape == (16, 4, 2) and np.isfinite(paths).all()
        assert np.max(np.linalg.norm(np.diff(paths, axis=0), axis=-1)) <= .2 + 1e-8
        assert np.all(paths >= model.low-1e-8) and np.all(paths <= model.high+1e-8)
        exposure = np.zeros(4)
        for step in range(1, 16):
            history = paths[:step].reshape(-1, 2)
            exposure += model.hazard(paths[step]) + model.config.beta * np.exp(-model.kernel(paths[step], history).sum(axis=1))
        uncertainty = np.exp(-model.kernel(model.grid, paths.reshape(-1, 2)).sum(axis=1)).mean()
        separation = min(np.linalg.norm(paths[:, i]-paths[:, j], axis=-1).min() for i in range(4) for j in range(i))
        assert np.allclose(exposure, row['exposure'], rtol=0, atol=1e-10)
        computed = [uncertainty, exposure.sum(), model.values @ exposure, separation]
        assert np.allclose(computed, [row[k] for k in keys], rtol=0, atol=1e-9)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sections = []
    for ax, key, title, en in zip(axes.flat, keys, names, english):
        items = []
        for seed in plan['seeds']:
            differences = []
            for budget in plan['iterations']:
                pair = {r['mode']: r for r in rows if r['seed'] == seed and r['iterations'] == budget}
                delta = pair['social'][key]-pair['private'][key]
                stored = next(c for c in data['contrasts'] if c['seed'] == seed and c['iterations'] == budget)
                assert np.isclose(delta, stored['social_minus_private'][key], rtol=0, atol=1e-12)
                differences.append(delta)
                items.append(f'<li>זרע {seed}, {budget} איטרציות: אישי {pair["private"][key]:.6f}; חברתי {pair["social"][key]:.6f}; הפרש <bdi>{delta:+.6f}</bdi>.</li>')
            ax.plot(range(3), differences, 'o-', label=f'Seed {seed}')
        ax.axhline(0, color='#777', linewidth=.7)
        ax.set(title=en, xticks=range(3), xticklabels=plan['iterations'], xlabel='Inner iterations per agent', ylabel='Social minus private')
        ax.legend(fontsize=8)
        sections.append(f'<section><h2>{title}</h2><ul>{"".join(items)}</ul></section>')
    fig.tight_layout(); fig.savefig(OUT / 'comparison.png', dpi=160); plt.close(fig)
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>רגישות לתקציב האופטימיזציה</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}ul{padding-inline-start:24px}li{margin-bottom:12px}</style><main><h1>האם תקציב האופטימיזציה משנה את הממצא?</h1><section><p>18 ריצות שנקבעו מראש: שלושה זרעים, תועלת אישית או חברתית, ו־4, 16 או 64 איטרציות פנימיות לכל סוכן. ארבעה רובוטים, 15 צעדי ביצוע, רשת 40×40 והמשך תכנית עם רעש גאוסי 0.02. כל שש ריצות ארבע האיטרציות נדרשו לשחזר בדיוק את הבדיקה הקודמת.</p><p>זהו שחזור חלקי עם הנחות מימוש מפורשות. התועלת החברתית מוכתבת מראש; אין למידת אלטרואיזם. מספר איטרציות גדול יותר אינו הוכחה לשיווי משקל: בכל צעד ביצוע יש רק מעבר סדרתי אחד בין הסוכנים.</p></section><section><a href="comparison.png"><img src="comparison.png" alt="השינוי בהפרש בין תכנון חברתי לאישי עם תקציב האופטימיזציה"></a><p>כל קו מחבר אותו זרע בתקציבים שונים. באי־ודאות ובחשיפה ערך שלילי פירושו ערך קטן יותר בתכנון החברתי; במרחק ערך חיובי פירושו הפרדה גדולה יותר. חשיפה היא מדד שדה, לא הסתברות השבתה מכוילת. שלושת הזרעים נבדקו בעבר ולכן זו בדיקת רגישות חקרנית.</p></section>'''
    page += ''.join(sections)
    page += '<section><h2>מגבלות</h2><ul>' + ''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limits']) + '</ul><p><a href="plan.json">פרוטוקול</a> · <a href="result.json">כל הנתונים</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    print('All 18 raw trajectories and derived contrasts verified; report generated')


if __name__ == '__main__':
    main()
