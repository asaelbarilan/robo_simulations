from pathlib import Path
import argparse, base64, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    models=[json.loads(f.read_text()) for f in sorted(root.glob('budget*_seed*.json'))]
    rows=[]
    for m in models:
        r=dict(budget=m['config']['movement_budget'],alpha=m['alpha'],seed=m['seed'],optimizer=m['optimizer'])
        for mode,values in m['evaluations'].items():
            for metric in ('goal','team_return','initial_max_probability'):
                r[mode+'_'+metric]=float(np.mean([v[metric] for v in values]))
            r[mode+'_initial_owner_material']=float(np.mean([v['material'][v['initial_owner']] for v in values]))
            r[mode+'_costly_success']=float(np.mean([v['goal'] and v['material'][v['initial_owner']]<0 for v in values]))
        rows.append(r)
    if len(rows)!=36:raise ValueError(f'Incomplete: {len(rows)}/36; do not publish final aggregate')
    summary=[]
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
    for row,budget in enumerate((6,18)):
        for col,mode in enumerate(('greedy','stochastic')):
            ax=axes[row,col]
            for optimizer,color,offset in [('sgd','#367eb8',-.13),('adam','#dc862d',.13)]:
                means=[]
                for i,alpha in enumerate((0,.5,1)):
                    selected=[r for r in rows if r['budget']==budget and r['alpha']==alpha and r['optimizer']==optimizer]
                    values=[r[mode+'_goal'] for r in selected];means.append(np.mean(values))
                    ax.scatter(np.full(3,i+offset),values,color=color,s=30,alpha=.6)
                ax.plot(np.arange(3)+offset,means,color=color,label=optimizer.upper())
            ax.set_xticks(range(3),['Individual','Social .5','Team'])
            ax.set_ylim(-.04,1.04);ax.set_ylabel('Goal frequency')
            ax.set_title(f'Budget {budget}m / {mode}');ax.legend()
        for alpha in (0,.5,1):
            for optimizer in ('sgd','adam'):
                selected=[r for r in rows if r['budget']==budget and r['alpha']==alpha and r['optimizer']==optimizer]
                summary.append(dict(budget=budget,alpha=alpha,optimizer=optimizer,
                    **{k:float(np.mean([r[k] for r in selected])) for k in rows[0] if k.startswith(('greedy_','stochastic_'))}))
    fig.suptitle('600 episodes per model; dots are 3 independent training runs')
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
    (root/'summary.json').write_text(json.dumps(dict(models=36,per_seed=rows,means=summary),indent=2),encoding='utf8')
    pic=base64.b64encode((root/'comparison.png').read_bytes()).decode()
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>תגמול או אופטימיזציה?</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;background:#f3f6fb;color:#16253b}section{background:white;padding:20px;border-radius:12px;margin:20px 0}img{width:100%}a{color:#145a9d}h1,h2{line-height:1.4}@media(prefers-color-scheme:dark){body{background:#101b2b;color:#eef5ff}section{background:#1d2b3e}a{color:#9bd0ff}}</style><h1>משחק המסירות: תגמול או איכות האימון?</h1>',
           '<p>36 אימונים חדשים: אותו משחק בתלת־ממד, אותו מידע ואותו תקציב של 600 אפיזודות. ההבדל בין SGD ל־Adam הוא עדכון הפרמטרים. שלושה זרעי אימון לכל שילוב ו־100 אפיזודות הערכה חדשות לכל מודל, בשתי דרכי בחירת פעולה.</p>',
           '<img alt="הצלחה בשתי שיטות האימון; כל נקודה היא אימון עצמאי" src="data:image/png;base64,'+pic+'">']
    for budget in (6,18):
        parts.append(f'<section><h2>מגבלת תנועה {budget} מטרים</h2>')
        for alpha,label in [(0,'אישי'),(.5,'חברתי 0.5'),(1,'קבוצתי')]:
            parts.append('<p><b>'+label+'</b><br>')
            for r in [r for r in summary if r['budget']==budget and r['alpha']==alpha]:
                parts.append(f'{r["optimizer"].upper()}: הצלחה בבחירה דטרמיניסטית {r["greedy_goal"]:.1%}; בדגימת מדיניות {r["stochastic_goal"]:.1%}; הסתברות התחלתית מרבית לפעולה {r["stochastic_initial_max_probability"]:.1%}.<br>')
            parts.append('</p>')
        parts.append('</section>')
    parts.append('<section><h2>מה אפשר להסיק?</h2><p>יש לפרש את פערי התגמול יחד עם השונות בין האימונים ועם הפער בין דגימה לבחירה דטרמיניסטית. הסתברות מרבית היא ריכוז של התפלגות פעולות, ולא ביטחון שהפעולה נכונה. אף שיטה אינה מוכחת כאן כמתכנסת או מיטבית.</p><p>זהו ניסוי אבחוני עם קצב למידה יחיד לכל שיטה, לא תחרות מכוונת היטב בין אופטימייזרים. אותו קצב נומינלי אינו אותו גודל עדכון בפועל. אלטרואיזם לא נלמד כפרמטר: המשקל החברתי עדיין קבוע. אין להסיק מכאן על בטיחות של רובוטים כלליים.</p><p><a href="https://arxiv.org/abs/1412.6980">מקור Adam</a> · <a href="../../docs/ball_optimizer_protocol.md">הפרוטוקול שנכתב לפני הריצה</a> · <a href="summary.json">כל תוצאות זרעי האימון</a> · <a href="../ball_relay_v1/index.html">הפיילוט הראשון והסרטונים</a></p></section></html>')
    (root/'index.html').write_text('\n'.join(parts),encoding='utf8')
    print(json.dumps(summary))


if __name__=='__main__':main()
