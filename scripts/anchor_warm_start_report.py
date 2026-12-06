"""Audit and render the complete paired anchor initialization study."""
from pathlib import Path
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'examples/anchor_warm_start_study_v1'


def main():
    data = json.loads((OUT/'result.json').read_text())
    plan = json.loads((OUT/'plan.json').read_text())
    assert json.loads((OUT/'progress.json').read_text())['completed'] == 12
    rows = data['rows']
    assert len(rows) == 12 and len({(r['seed'], r['mode'], r['condition']) for r in rows}) == 12
    keys = ['mean_uncertainty', 'raw_executed_exposure', 'value_weighted_exposure', 'minimum_executed_pairwise_distance']
    labels = ['אי־ודאות ממוצעת', 'חשיפה מצטברת', 'חשיפה משוקללת בערך הרובוטים', 'מרחק מזערי בין רובוטים']
    english = ['Mean uncertainty', 'Raw exposure', 'Value-weighted exposure', 'Minimum separation']
    for r in rows:
        raw = json.loads((OUT/f'{r["condition"]}_{r["mode"]}_{r["seed"]}.json').read_text())
        assert raw == r
        p = np.asarray(r['paths'])
        assert p.shape == (16, 4, 2) and np.isfinite(p).all()
        assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=-1)) <= .2+1e-8
        distance = min(np.linalg.norm(p[:,i]-p[:,j], axis=-1).min() for i in range(4) for j in range(i))
        assert np.isclose(distance, r[keys[-1]]) and np.isclose(sum(r['exposure']), r[keys[1]])
        assert np.isclose(np.dot(plan['config']['values'], r['exposure']), r[keys[2]])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    sections = []
    for ax, key, label, en in zip(axes.flat, keys, labels, english):
        items = []
        for x, condition in enumerate(plan['conditions']):
            deltas = []
            for seed in plan['seeds']:
                pair = {r['mode']:r for r in rows if r['condition']==condition and r['seed']==seed}
                delta = pair['social'][key]-pair['private'][key]
                stored = next(c for c in data['contrasts'] if c['condition']==condition and c['seed']==seed)
                assert np.isclose(delta, stored['social_minus_private'][key])
                deltas.append(delta)
                items.append(f'<li>{"אתחול חדש" if x==0 else "המשך תכנית"}, זרע {seed}: אישי {pair["private"][key]:.6f}, חברתי {pair["social"][key]:.6f}; הפרש <bdi>{delta:+.6f}</bdi>.</li>')
            ax.plot([x-.08, x, x+.08], deltas, 'o', color=['#246c9e','#a65c25'][x])
            ax.plot([x-.18,x+.18], [np.mean(deltas)]*2, color='black', lw=2)
        ax.axhline(0, color='#888', lw=.7)
        ax.set(title=en, xticks=[0,1], xticklabels=['Fresh directions','Shift + Gaussian noise'], ylabel='Social minus private')
        sections.append(f'<section><h2>{label}</h2><ul>{"".join(items)}</ul></section>')
    fig.tight_layout(); fig.savefig(OUT/'comparison.png', dpi=160); plt.close(fig)
    limits = ''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limits'])
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>רגישות שחזור המאמר לאתחול</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}ul{padding-inline-start:24px}li{margin-bottom:12px}</style><main><h1>עד כמה שחזור המאמר רגיש לאתחול המסלולים?</h1><section><p>12 ריצות: שלושה זרעים, תועלת אישית או חברתית, ואתחול חדש או המשך מהתכנית הקודמת. בכל ריצה ארבעה רובוטים, רשת 40×40 ו־15 צעדי ביצוע. התועלת החברתית מוגדרת מראש; אין כאן למידת אלטרואיזם.</p><p>בחלופת ההמשך הזזנו את התכנית בצעד אחד, שכפלנו את נקודת הסיום והוספנו רעש גאוסי בסטיית תקן 0.02 לנקודות החופשיות לפני הטלה למרחב האפשרי. הצעד הראשון זהה בזוגות ההשוואה. זהו כלל שחזור שלנו: המאמר מציין הפרעות לאתחול אך אינו מספק את כל הפרטים.</p><p>לא הושלמו 50 חזרות, חמש תצורות הערכים או התאמה מלאה לפרמטרי המחברים. התוצאות אינן מאשרות או מפריכות את המאמר.</p></section><section><a href="comparison.png"><img src="comparison.png" alt="הפרשי חברתי פחות אישי לכל זרע ושיטת אתחול"></a><p>כל נקודה היא זרע, והקו השחור הוא ממוצע של שלושה זרעים. באי־ודאות ובחשיפה הפרש שלילי מציין ערך קטן יותר בתכנון החברתי; במרחק הפרש חיובי מציין הפרדה גדולה יותר. חשיפה היא מדד שדה, לא הסתברות השבתה מכוילת.</p></section>'''
    page += ''.join(sections)
    page += '<section><h2>מה עדיין חסר לשחזור?</h2><ul>'+limits+'</ul><p><a href="plan.json">התכנית והנחות המימוש</a> · <a href="result.json">כל המסלולים והמדדים</a> · <a href="https://arxiv.org/html/2608.28409v1">מאמר הבסיס</a> · <a href="../private_reward_index.html">מצב המחקר העדכני</a></p></section></main></html>'
    (OUT/'index.html').write_text(page, encoding='utf-8')
    print(json.dumps(data['contrasts'], indent=2))


if __name__ == '__main__':
    main()
