"""Report all six cleaning-availability interventions with individual returns."""
from pathlib import Path
import hashlib
import html
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'examples/socialjax_cleaning_ablation_v1'


def main():
    data = json.loads((OUT/'result.json').read_text())
    progress = json.loads((OUT/'progress.json').read_text())
    assert progress['status'] == 'completed' and len(progress['completed']) == 6
    planpath = ROOT/'docs/socialjax_cleanup_cleaning_ablation_plan.json'
    assert hashlib.sha256(planpath.read_bytes()).hexdigest() == data['plan_sha256']
    assert len(data['rows']) == 96
    assert len({(r['budget'], r['seed'], r['policy'], r['world']) for r in data['rows']}) == 96
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    sections, summary, maximum = [], [], 0.
    for ax, budget in zip(axes, [800000, 8000000]):
        chart = {'normal': [], 'no_clean': []}
        items = []
        for seed in [30, 31, 32]:
            details = []
            for policy in ['initial', f'trained_{budget}']:
                rows = [r for r in data['rows'] if r['budget'] == budget and r['seed'] == seed and r['policy'] == policy]
                assert sorted(r['world'] for r in rows) == list(range(27001, 27009))
                arrays = {k: np.asarray([r['private_returns'][k] for r in rows]) for k in chart}
                assert all(a.shape == (8, 7) for a in arrays.values())
                for row in rows:
                    base = ROOT/f'examples/socialjax_private_{budget}_seed{seed}_v1'
                    for mode, folder in [('normal', 'eval'), ('no_clean', 'eval_no_clean')]:
                        with np.load(base/folder/f'cleanup_{row["world"]}_{policy}.npz') as trace:
                            assert np.array_equal(trace['rewards'].sum(0), row['private_returns'][mode])
                            if mode == 'no_clean':
                                assert np.array_equal(trace['actions'], np.where(trace['intended'] == 8, 6, trace['intended']))
                delta = arrays['normal'] - arrays['no_clean']
                assert np.allclose(delta, [r['normal_minus_no_clean'] for r in rows], atol=1e-8, rtol=0)
                means = {k: float(a.sum(1).mean()) for k, a in arrays.items()}
                summary.append(dict(budget=budget, seed=seed, policy=policy, mean_team_returns=means,
                                    mean_normal_minus_no_clean_by_agent=delta.mean(0).tolist()))
                label = 'לפני אימון' if policy == 'initial' else 'אחרי אימון'
                personal = ', '.join(f'{v:+.2f}' for v in delta.mean(0))
                details.append(f'<p>{label}: תגמול קבוצתי ממוצע {means["normal"]:.3f} עם ניקוי, '
                               f'{means["no_clean"]:.3f} בלעדיו. הפרש ממוצע לכל סוכן (עם פחות בלי): '
                               f'<bdi dir="ltr">{personal}</bdi>.</p>')
                if policy != 'initial':
                    for k, value in means.items():
                        chart[k].append(value)
                        maximum = max(maximum, value)
            items.append(f'<section><h3>זרע {seed}</h3>{"".join(details)}</section>')
        x = np.arange(3)
        ax.bar(x-.18, chart['normal'], width=.36, label='Cleaning available', color='#246c9e')
        ax.bar(x+.18, chart['no_clean'], width=.36, label='Cleaning replaced by stay', color='#ad7845')
        ax.set(xticks=x, xticklabels=['30', '31', '32'], xlabel='Training seed',
               ylabel='Mean sum of private returns', title=f'Trained {budget:,} steps')
        ax.legend(fontsize=8)
        sections.append(f'<h2>תקציב {budget:,} צעדים</h2>'+''.join(items))
    axes[0].set_ylim(0, max(1., maximum*1.1))
    fig.tight_layout(); fig.savefig(OUT/'comparison.png', dpi=160); plt.close(fig)
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2))
    limits = ''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limits'])
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>האם ההצלחה תלויה בניקוי?</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;border-radius:12px;margin:16px 0}h1{font-size:28px}h2{font-size:23px}h3{font-size:21px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}li{margin-bottom:12px}ul{padding-inline-start:24px}</style><main><h1>האם ההצלחה תלויה באפשרות לנקות?</h1><section><p>אותן רשתות, אותם תגמולים אישיים ואותם שמונה עולמות. בכל פעם שהמדיניות ביקשה לנקות, החלפנו את הפעולה בעמידה במקום. ההתערבות חלה על כל שבעת הסוכנים. נשמרו גם תוצאות המדיניות הלא־מאומנת וכל שש המדיניות הסופיות.</p><p>שינוי בתוצאה מראה תלות באפשרות הניקוי עבור המדיניות הקבועה. הוא אינו מודד את המחיר האישי של פעולת עזרה בודדת, ואינו מוכיח מניע אלטרואיסטי. לא אימנו מחדש לאחר השבתת הפעולה.</p></section>'''
    page += ''.join(sections)
    page += '<section><a href="comparison.png"><img src="comparison.png" alt="תגמול עם ניקוי ובלעדיו בכל זרע ותקציב"></a><p>קנה מידה אנכי משותף; כל עמודה היא ממוצע שמונה עולמות של אימון אחד.</p></section><section><h2>גבולות המסקנה</h2><ul>'+limits+'</ul><p><a href="result.json">נתונים מלאים</a> · <a href="../../docs/socialjax_cleanup_cleaning_ablation_plan.json">תכנית הבקרה</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (OUT/'index.html').write_text(page, encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
