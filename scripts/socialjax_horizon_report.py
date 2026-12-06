"""Audit matched configurations and report every predeclared horizon run."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'examples/socialjax_horizon_study_v1'
plan=json.loads((OUT/'plan.json').read_text())
progress=json.loads((OUT/'progress.json').read_text())
assert len(progress['completed'])==6, 'Report requires all planned runs'
rows=[];initial_traces={};paired_configs={};stocks_by_gamma={g:[] for g in plan['gammas']}
for run in progress['completed']:
    seed,gamma=run['seed'],run['gamma'];base=ROOT/'examples'/run['directory']
    p=json.loads((base/'harvest_open_protocol.json').read_text());cfg=p['executed_config']
    r=json.loads((base/'harvest_open_result.json').read_text())
    e=json.loads((base/'eval/harvest_open.json').read_text())
    assert p['source_commit']=='ac976f2911a2831760b53ac89a5c4229b1c6e12d'
    assert cfg['SEED']==seed and cfg['GAMMA']==gamma
    assert not cfg['PARAMETER_SHARING'] and not any(p['effective_reward_flags'].values())
    assert cfg['TOTAL_TIMESTEPS']==800000 and r['optimizer_steps']==[3200]*7
    assert e['seeds']==plan['evaluation_seeds']
    checksum=hashlib.sha256((base/'harvest_open_params.msgpack').read_bytes()).hexdigest()
    assert checksum==run['checkpoint_sha256']==e['checkpoint_sha256']
    paired_configs[(seed,gamma)]={k:v for k,v in cfg.items() if k!='GAMMA'}
    all_rewards={};all_stocks={}
    for label in ['initial','trained_800000']:
        rewards=[];stocks=[]
        for world in plan['evaluation_seeds']:
            path=base/'eval'/f'harvest_open_{world}_{label}.npz'
            with np.load(path) as z:
                rr=z['rewards'];aa=z['actions']
                assert rr.shape==(1000,7) and np.flatnonzero(z['dones']).tolist()==[999]
                recorded=next(x for x in e['rows'] if x['seed']==world and x['policy']==label)
                assert np.array_equal(rr.sum(0),recorded['returns_by_agent'])
                if 'apples_before_step' in z:
                    stock=z['apples_before_step']
                else:
                    with np.load(base/'eval_ecology'/path.name) as extra:
                        assert np.array_equal(rr,extra['rewards']) and np.array_equal(aa,extra['actions'])
                        stock=extra['apples_before_step']
                assert stock.shape==(1000,) and (stock>=0).all()
                if label=='initial':
                    key=(seed,world)
                    if key in initial_traces:
                        assert np.array_equal(rr,initial_traces[key][0])
                        assert np.array_equal(aa,initial_traces[key][1])
                    else:initial_traces[key]=(rr.copy(),aa.copy())
                rewards.append(rr);stocks.append(stock)
        all_rewards[label]=np.stack(rewards);all_stocks[label]=np.stack(stocks)
    trained=all_rewards['trained_800000'];initial=all_rewards['initial']
    stock=all_stocks['trained_800000'];zero_steps=[]
    for trace in stock:
        zeros=np.flatnonzero(trace==0)
        if len(zeros):
            zero_steps.append(int(zeros[0]));assert (trace[zeros[0]:]==0).all()
    row=dict(seed=seed,gamma=gamma,directory=run['directory'],
        initial_team_return=float(initial.sum((1,2)).mean()),
        trained_team_return=float(trained.sum((1,2)).mean()),
        trained_mean_return_by_agent=trained.sum(1).mean(0).tolist(),
        initial_mean_return_by_agent=initial.sum(1).mean(0).tolist(),
        initial_zero_stock_episodes=int((all_stocks['initial']==0).any(1).sum()),
        trained_zero_stock_episodes=len(zero_steps),first_zero_steps=zero_steps,
        final_stock_mean=float(stock[:,-1].mean()),discounted={})
    for score_gamma in plan['gammas']:
        weights=np.power(score_gamma,np.arange(1000))[None,:,None]
        row['discounted'][str(score_gamma)]=dict(
            initial_by_agent=(initial*weights).sum(1).mean(0).tolist(),
            trained_by_agent=(trained*weights).sum(1).mean(0).tolist())
    rows.append(row);stocks_by_gamma[gamma].append(stock)
for seed in plan['training_seeds']:
    assert paired_configs[(seed,.99)]==paired_configs[(seed,.999)], 'More than gamma changed'
groups=[]
for gamma in plan['gammas']:
    rr=[r for r in rows if r['gamma']==gamma]
    groups.append(dict(gamma=gamma,training_seeds=len(rr),
        mean_trained_team_return=float(np.mean([r['trained_team_return'] for r in rr])),
        trained_team_return_by_seed=[r['trained_team_return'] for r in rr],
        total_zero_stock_episodes=sum(r['trained_zero_stock_episodes'] for r in rr),
        total_eval_episodes=len(rr)*len(plan['evaluation_seeds'])))
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for seed in plan['training_seeds']:
    rr=sorted([r for r in rows if r['seed']==seed],key=lambda r:r['gamma'])
    axes[0].plot([0,1],[r['trained_team_return'] for r in rr],'-o',label=f'Train seed {seed}')
axes[0].set_xticks([0,1],['gamma=0.99','gamma=0.999']);axes[0].set_ylabel('Undiscounted team return')
axes[0].set_title('Each point averages eight evaluation worlds')
for gamma,stock in stocks_by_gamma.items():
    axes[1].plot(np.concatenate(stock).mean(0),label=f'gamma={gamma}')
axes[1].set_xlabel('Step');axes[1].set_ylabel('Remaining apples');axes[1].set_title('Mean stock, all three training seeds')
for ax in axes:ax.grid(alpha=.2);ax.legend()
fig.savefig(OUT/'horizon.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["seed"]}</td><td>{r["gamma"]}</td><td>{r["initial_team_return"]:.1f}</td><td>{r["trained_team_return"]:.1f}</td><td>{r["trained_zero_stock_episodes"]}/8</td></tr>' for r in rows)
discount_table=''.join(f'<tr><td>{r["seed"]}</td><td>{r["gamma"]}</td><td>{sum(r["discounted"]["0.99"]["trained_by_agent"]):.1f}</td><td>{sum(r["discounted"]["0.999"]["trained_by_agent"]):.1f}</td></tr>' for r in rows)
result=dict(groups=groups,runs=rows,verification=dict(status='passed',
    checks=['All six planned configurations completed','Within each seed, configs differ only in gamma',
            'Initial policies give identical actions/rewards within pairs',
            'Own rewards only and separate networks','Checkpoint hashes and optimizer steps',
            'All 96 evaluation traces reproduce reported individual returns',
            'Zero apple stock remains zero until terminal boundary']),
    limits=plan['limits'])
(OUT/'summary.json').write_text(json.dumps(result,indent=2))
finding='; '.join(f'γ={g["gamma"]}: תגמול כולל ממוצע {g["mean_trained_team_return"]:.1f}, דלדול מלא ב־{g["total_zero_stock_episodes"]}/{g["total_eval_episodes"]} אפיזודות' for g in groups)
html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>אופק היוון ושימור משאב</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f2f5fa;color:#162538;font:18px/1.8 Arial;margin:0}main{max-width:930px;margin:auto;padding:16px}section{background:white;padding:18px;border-radius:12px;margin:16px 0}h1{font-size:28px;line-height:1.4}h2{font-size:23px}a{color:#0755a0;overflow-wrap:anywhere}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:6px;border-bottom:1px solid #ccc;text-align:right}.note{background:#fff0c2}</style><main><h1>האם אופק היוון ארוך יותר מונע דלדול?</h1><section class="note"><p>FINDING.</p><p>Harvest Open בלבד; שלושה זרעי אימון לכל תנאי, 800 אלף צעדים לכל אימון, שבע רשתות נפרדות. התגמול אישי בלבד. המדיניות הסופית נקבעה לפי התקציב, ולא לפי הצלחה. זהו ניסוי אבחוני בתקציב מותאם, לא שחזור מלא של המאמר ולא הוכחה לאלטרואיזם.</p></section><section><h2>השוואה מזווגת</h2><p>בכל זוג נשמרו האתחול, מספר הסביבות, התקציב, האופטימייזר, התצפיות ו־GAE λ=0.95. רק γ השתנה. בדקנו שהאתחול מפיק פעולות ותגמולים זהים בכל זוג.</p><img src="horizon.png" alt="Paired training-seed returns and apple-stock trajectories"><table><thead><tr><th>זרע אימון</th><th>γ</th><th>אתחול</th><th>מאומן</th><th>דלדול</th></tr></thead><tbody>TABLE</tbody></table><p>התגמול בטבלה הוא סכום ללא היוון, בממוצע לשמונה אפיזודות הערכה. 24 אפיזודות בכל תנאי אינן 24 אימונים עצמאיים: יש רק שלושה זרעי אימון.</p></section><section><h2>מדידה משותפת של היוון</h2><p>כל מדיניות נמדדה בשני מקדמי ההיוון, ללא אימון נוסף. להשוואה הוגנת משווים בתוך אותה עמודת מדידה, לא בין עמודות.</p><table><thead><tr><th>זרע</th><th>γ באימון</th><th>ציון γ=.99</th><th>ציון γ=.999</th></tr></thead><tbody>DISCOUNT</tbody></table></section><section><h2>מה עדיין לא הוכרע?</h2><p>הגדלת γ אינה מוסיפה זיכרון של שותפים, מודל תגובות או מנגנון הדדיות. גם λ ואופן האמידה משפיעים על שיוך תגמולים מאוחרים לפעולות. התקציב קצר מזה של המאמר, והרשת ללא זיכרון מפורש. לכן הניסוי בוחן שינוי יחיד; הוא אינו מבחן של כל אפשרויות הלמידה מתגמול אישי.</p><p>נשמרה גרסת השחזור המקורית של המחברים, הכוללת מגבלת חפיפת סוכנים שדווחה בהמשך. זרעי הבדיקה הם זרעי פיתוח משותפים, לא מבחן חיצוני מוגן. לפני טענה חזקה נדרשים תקציב רחב יותר, בקרות נוספות ומשימה רובוטית.</p></section><section><a href="plan.json">תוכנית שנקבעה מראש</a> · <a href="summary.json">נתונים ואימות</a> · <a href="../socialjax_private_800000_seed30_v1/index.html">האבחון הקודם</a> · <a href="https://arxiv.org/html/2503.14576v3">מאמר SocialJax</a></section></main></html>'''
(OUT/'index.html').write_text(html.replace('FINDING',finding).replace('TABLE',table).replace('DISCOUNT',discount_table),encoding='utf-8')
print(json.dumps(groups))
