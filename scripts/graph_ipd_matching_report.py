"""Paired frozen matching comparison, with regression against published summaries."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from graph_ipd_evaluation_metrics import world_metrics

ROOT = Path(__file__).resolve().parents[1] / 'examples'
SEEDS = list(range(10000, 10008))


def summarize(round_number):
    results = {}
    for condition in ['original', 'corrected']:
        worlds, audits = {}, {}
        checkpoint = ROOT / f'graph_ipd_long_{condition}_v1/policy_rep0_round{round_number}.pt'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        for mode in ['self', 'random']:
            path = ROOT / f'graph_ipd_eval{round_number}_{condition}_{mode}_v1'
            protocol = json.loads((path / 'protocol.json').read_text())
            audit = json.loads((path / 'result.json').read_text())
            assert protocol['checkpoint_sha256'] == digest
            assert protocol['mode'] == mode and protocol['steps'] == 1000 and protocol['seeds'] == SEEDS
            assert not protocol['learning'] and not audit['plumbing_only']
            assert [w['seed'] for w in audit['worlds']] == SEEDS
            assert all(w['policy_unchanged'] and len(w['actors']) == 64 for w in audit['worlds'])
            worlds[mode] = [world_metrics(path / f'world{s}', 1000) for s in SEEDS]
            audits[mode] = audit
        for a, b in zip(audits['self']['worlds'], audits['random']['worlds']):
            assert [x['policy_sha256'] for x in a['actors']] == [x['policy_sha256'] for x in b['actors']]
        coop = {m: np.array([w['cooperative_fraction'] for w in ws]) for m, ws in worlds.items()}
        returns = {m: np.array([[a['private_return'] for a in w['agents']] for w in ws]) for m, ws in worlds.items()}
        rates = {m: np.array([[a['private_payoff_per_interaction'] for a in w['agents']] for w in ws]) for m, ws in worlds.items()}
        delta = returns['self'] - returns['random']
        summary = dict(cooperation_learned=float(coop['self'].mean()), cooperation_random=float(coop['random'].mean()),
            cooperation_paired_world_differences=(coop['self']-coop['random']).tolist(),
            mean_private_return_delta=float(delta.mean()), mean_private_return_learned=float(returns['self'].mean()),
            mean_private_return_random=float(returns['random'].mean()), player_mean_private_return_deltas=delta.mean(0).tolist(),
            player_mean_payoff_per_interaction_deltas=(rates['self']-rates['random']).mean(0).tolist())
        results[condition] = dict(summary=summary, worlds=worlds, private_return_differences_by_world_and_player=delta.tolist(), checkpoint_sha256=digest)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', type=int, choices=[20000, 50000, 100000, 200000], required=True)
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    out = ROOT / f'graph_ipd_eval{args.round}_comparison_v1'
    results = summarize(args.round)
    if args.verify_existing:
        previous = json.loads((out / 'result.json').read_text())['conditions']
        for condition, data in results.items():
            for key, value in data['summary'].items():
                assert np.allclose(value, previous[condition]['summary'][key], rtol=0, atol=1e-10), (condition, key)
        print('All paired cooperation, private return and per-interaction summaries reproduce published results')
        return
    assert not out.exists(), 'Do not overwrite a published comparison'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sections = []
    for row, (condition, data) in enumerate(results.items()):
        summary = data['summary']
        for a, b in zip(data['worlds']['random'], data['worlds']['self']):
            axes[row, 0].plot([0, 1], [a['cooperative_fraction'], b['cooperative_fraction']], 'o-', alpha=.6)
        axes[row, 0].set(title=condition, xticks=[0, 1], xticklabels=['Random matching', 'Learned matching'], ylim=(0, 1), ylabel='Cooperative fraction')
        delta = np.asarray(summary['player_mean_private_return_deltas'])
        axes[row, 1].bar(range(32), delta)
        axes[row, 1].axhline(0, color='#555', linewidth=.8)
        axes[row, 1].set(xlabel='Player ID', ylabel='Mean personal return difference', title='Learned minus random; 8 worlds')
        label = 'קוד המקור' if condition == 'original' else 'עם שני תיקוני הקוד'
        positive, negative = int((delta > 1e-8).sum()), int((delta < -1e-8).sum())
        sections.append(f'<section><h2>{label}</h2><p>פעולות משתפות: {summary["cooperation_learned"]:.1%} עם בחירה נלמדת מול {summary["cooperation_random"]:.1%} עם שידוך אקראי.</p><p>רווח אישי מצטבר ממוצע: <bdi>{summary["mean_private_return_learned"]:.3f}</bdi> מול <bdi>{summary["mean_private_return_random"]:.3f}</bdi>. לפי ממוצע שמונת העולמות, {positive} סוכנים הרוויחו יותר עם בחירה נלמדת, {negative} פחות ו־{32-positive-negative} ללא שינוי.</p></section>')
    out.mkdir()
    fig.tight_layout(); fig.savefig(out / 'comparison.png', dpi=160); plt.close(fig)
    result = dict(training_round=args.round, status='All32 frozen evaluation worlds complete', conditions=results,
        limitations=['One trained population per condition; worlds are not independent training seeds', 'Matching changed at evaluation, not a random-matching training baseline', 'Global opponent histories; not communication-free robots', 'Cooperation and population mean material payoff are algebraically dependent', 'No proof of intrinsic altruism, convergence or causal individual sacrifice'])
    (out / 'result.json').write_text(json.dumps(result, indent=2))
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:23px}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}</style><main>'''
    page += f'<h1>הערכה לאחר {args.round:,} סבבי אימון</h1><section><p>אותם מודלים, עם בחירת שותפים נלמדת או שידוך אקראי: שמונה עולמות קבועים, 1,000 סבבים בכל עולם, ללא עדכון משקלים. אוכלוסיית אימון אחת לכל גרסת קוד.</p></section>'
    page += ''.join(sections) + '<section><a href="comparison.png"><img src="comparison.png" alt="שיתוף פעולה והפרשי רווח אישיים"></a><p>ההפרש הוא בין כללי מפגש בזמן ההערכה. הוא אינו מודד הקרבה של פעולה בודדת, ואינו משווה לאימון מלכתחילה עם שותפים אקראיים. שמונת העולמות אינם שמונה אימונים עצמאיים.</p><p>שיעור שיתוף הפעולה והרווח הממוצע באוכלוסייה קשורים אלגברית. הנתונים כוללים גם רווח לכל מפגש ולכל סוכן. אין כאן הוכחה להעדפה אלטרואיסטית, להתכנסות או ליכולת פעולה ללא תקשורת.</p><p><a href="result.json">כל הנתונים האישיים והבקרות</a> · <a href="../private_reward_index.html">הדף המרכזי</a></p></section></main></html>'
    (out / 'index.html').write_text(page, encoding='utf-8')
    print(json.dumps({k: v['summary'] for k, v in results.items()}))


if __name__ == '__main__':
    main()
