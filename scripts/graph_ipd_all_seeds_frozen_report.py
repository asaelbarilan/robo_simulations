"""Readable complete-population frozen evaluation; never render partial outcomes."""
import html
import json
import math
import statistics
from pathlib import Path

from graph_ipd_all_seeds_frozen import ROOT, OUT, PROTOCOL, cases, digest
from graph_ipd_all_seeds_report import NAMES

DEST = ROOT / 'examples/graph_ipd_all_seeds_frozen_analysis_v1'


def load_complete():
    if not (DEST / 'result.json').exists() or not (OUT / 'result.json').exists():
        raise SystemExit('Complete all populations, frozen evaluations and raw-data analysis first')
    data = json.loads((DEST / 'result.json').read_text())
    protocol = json.loads(PROTOCOL.read_text())
    manifest = json.loads((OUT / 'result.json').read_text())
    assert data['status'] == 'completed raw-payoff-verified analysis'
    assert manifest['status'] == 'completed' and len(manifest['cases']) == 30
    assert data['protocol_sha256'] == digest(PROTOCOL)
    assert data['manifest_sha256'] == digest(OUT / 'result.json')
    expected = {f'{label}_rep{rep}_{mode}' for label, rep, mode, _ in cases()}
    assert set(data['records']) == expected
    for name, record in data['records'].items():
        assert len(record['worlds']) == len(protocol['evaluation_world_seeds']) == 8
        for seed, world in zip(protocol['evaluation_world_seeds'], record['worlds']):
            raw = ROOT / 'examples' / f'graph_ipd_allseed_final_{name}_v1' / f'world{seed}' / 'summary_agent_raw.gz'
            assert digest(raw) == world['raw_sha256']
            assert [a['agent'] for a in world['agents']] == list(range(32))
    for name, summaries in data['population_summaries'].items():
        label, mode = name.rsplit('_', 1)
        for metric, summary in summaries.items():
            values = [data['records'][f'{label}_rep{r}_{mode}']['means'][metric] for r in range(3)]
            assert summary['population_values'] == values
            assert all(math.isfinite(x) for x in values)
            assert math.isclose(summary['mean'], statistics.mean(values), abs_tol=1e-10)
            assert math.isclose(summary['standard_error'], statistics.stdev(values)/math.sqrt(3), abs_tol=1e-10)
    return data


def main():
    data = load_complete()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summaries = data['population_summaries']
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for ax, metric, title in zip(axes, ['mutual_cooperation', 'private_return'],
                                ['Mutual CC fraction', 'Mean private cumulative return']):
        for i, entry in enumerate(summaries.values()):
            values = entry[metric]
            ax.scatter([i-.12, i, i+.12], values['population_values'], color='#226da5', zorder=3)
            ax.errorbar(i, values['mean'], yerr=values['standard_error'], fmt='_',
                        capsize=4, color='#aa4314', markersize=14)
        ax.set_ylabel(title)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylim(-.03, 1.03)
    axes[-1].set_xticks(range(len(summaries)), list(summaries), rotation=55, ha='right')
    fig.suptitle('Frozen final policies: all 3 training populations per condition\nEach dot averages 8 evaluation worlds; bars are descriptive +/-1 SE')
    fig.tight_layout()
    fig.savefig(DEST / 'frozen_populations.png', dpi=160)
    plt.close(fig)

    cards = []
    for name, entry in summaries.items():
        label, mode = name.rsplit('_', 1)
        mode_name = 'בחירת שותפים נלמדת' if mode == 'self' else 'בחירת שותפים אקראית'
        parts = []
        for metric, title in [('mutual_cooperation', 'שיעור מפגשי שיתוף פעולה הדדי'),
                              ('private_return', 'רווח אישי ממוצע לסוכן'),
                              ('player_mean_payoff_per_interaction', 'ממוצע הרווח האישי למפגש')]:
            s = entry[metric]
            values = ' · '.join(f'{i}: {x:.4f}' for i, x in enumerate(s['population_values']))
            parts.append(f'<p>{title}: <bdi>{s["mean"]:.4f} ± {s["standard_error"]:.4f}</bdi><br>כל זרעי האימון: <bdi>{values}</bdi></p>')
        cards.append(f'<section><h2>{NAMES[label]} — {mode_name}</h2>{"".join(parts)}</section>')
    personal = []
    for name, metrics in data['player_selection_differences'].items():
        values = metrics['private_return']
        assert len(values) == 32 and all(math.isfinite(x) for x in values)
        positive = sum(x > 1e-8 for x in values)
        negative = sum(x < -1e-8 for x in values)
        rows = ''.join(f'<li>סוכן {i}: <bdi>{x:+.4f}</bdi></li>' for i, x in enumerate(values))
        personal.append(f'<details><summary><bdi>{html.escape(name)}</bdi>: {positive} הרוויחו, {negative} הפסידו, {32-positive-negative} ללא שינוי</summary><ul>{rows}</ul></details>')
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>הערכת כל אוכלוסיות המשחק החוזר</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f2f5fa;color:#172536;font:18px/1.8 Arial;margin:0}main{max-width:1000px;margin:auto;padding:16px}section{background:#fff;border:1px solid #cbd4df;border-radius:12px;padding:18px;margin:16px 0}h1{font-size:28px}h2{font-size:22px}img{max-width:100%;height:auto}bdi,a,summary{overflow-wrap:anywhere}a{color:#07559d}details{margin:16px 0}</style><main><h1>מה נשמר לאחר האימון?</h1><section><p>30 הערכות מדיניות, 240 עולמות בדיקה. בכל תנאי מוצגות כל שלוש אוכלוסיות האימון, בלי בחירת זרע או נקודת אימון מוצלחים. המדיניות קבועה; השותפים מגיבים אך אינם ממשיכים ללמוד.</p><p>כל נקודה בגרף היא אוכלוסיית אימון אחת, לאחר מיצוע שמונה עולמות. שחקנים ועולמות אינם חזרות אימון עצמאיות. מוצגת שגיאת תקן אחת לתיאור הפיזור; זה אינו רווח סמך של 95%.</p><p>לבדיקת אורך הזיכרון משווים את קוד המקור באורכים 1, 5 ו־10. תיקוני קוד ואימון עם בחירת שותפים אקראית הם תנאים נפרדים. כל התגמולים אישיים, אך המידע על היסטוריות השחקנים גלובלי.</p></section><section><a href="frozen_populations.png"><img src="frozen_populations.png" alt="כל שלוש אוכלוסיות האימון בכל תנאי: שיתוף פעולה ורווח אישי"></a></section>'''
    page += ''.join(cards)
    page += '<section><h2>מי מרוויח מבחירת שותפים?</h2><p>לכל סוכן: הרווח עם בחירה נלמדת פחות הרווח עם בחירה אקראית בזמן הערכה, באותה מדיניות ובאותם זרעי עולם. המספרים ממוצעים על שמונה עולמות. אלה אינם הבדלים בין סוכנים שאומנו בשיטות שונות, ואינם בדיקת הקרבה בפעולה בודדת.</p>' + ''.join(personal) + '</section>'
    page += '<section><h2>מה אי אפשר להסיק?</h2><p>הצלחה קבוצתית אינה מוכיחה העדפה אלטרואיסטית פנימית. במשחק הזה הרווח הקבוצתי ושיעור הפעולות המשתפות קשורים מתמטית, ולכן אינם שתי ראיות עצמאיות. טרם נבדקו כאן רחפנים, חישה מקומית, אובדן סוכנים או הסתגלות לשותפים חדשים.</p><ul>'
    page += ''.join(f'<li dir="ltr">{html.escape(x)}</li>' for x in data['limits'])
    page += '</ul><p><a href="result.json">כל הנתונים</a> · <a href="../private_reward_index.html">דף המחקר</a></p></section></main></html>'
    (DEST / 'index.html').write_text(page, encoding='utf-8')
    (DEST / 'report_provenance.json').write_text(json.dumps(dict(analysis_sha256=digest(DEST/'result.json'),
        report_source_sha256=digest(Path(__file__))), indent=2))
    print('Complete-data report rendered; visual QA still required')


if __name__ == '__main__':
    main()
