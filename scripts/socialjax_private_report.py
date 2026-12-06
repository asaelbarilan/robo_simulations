"""Describe a fixed-budget private-reward run without selecting policies."""
from pathlib import Path
import json, sys, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
name=sys.argv[1] if len(sys.argv)>1 else 'socialjax_private_800000_seed30_v1'
assert Path(name).name==name and name.startswith('socialjax_private_')
out=ROOT/'examples'/name
plan=json.loads((out/'experiment_plan.json').read_text())
summary=[]; sections=[]
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,task in zip(axes,plan['tasks']):
    protocol=json.loads((out/f'{task}_protocol.json').read_text())
    result=json.loads((out/f'{task}_result.json').read_text())
    evaluation=json.loads((out/'eval'/f'{task}.json').read_text())
    cfg=protocol['executed_config']
    assert cfg['TOTAL_TIMESTEPS']==plan['training_steps_per_task']
    assert cfg['SEED']==plan['training_seed'] and not cfg['PARAMETER_SHARING']
    assert not any(protocol['effective_reward_flags'].values())
    assert evaluation['seeds']==plan['evaluation_seeds']
    assert evaluation['checkpoint_sha256']==hashlib.sha256((out/f'{task}_params.msgpack').read_bytes()).hexdigest()
    expected=cfg['TOTAL_TIMESTEPS']//cfg['NUM_STEPS']//cfg['NUM_ENVS']*cfg['NUM_MINIBATCHES']*cfg['UPDATE_EPOCHS']
    assert result['optimizer_steps']==[expected]*7
    assert round(sum(result['metrics']['returned_episode'])*cfg['NUM_STEPS']*cfg['NUM_ENVS'])==cfg['TOTAL_TIMESTEPS']//1000
    initial=[];trained=[];clean_initial=[];clean_trained=[];table=[];discounted={}
    for seed in evaluation['seeds']:
        matched=[]
        for label in ['initial',f'trained_{cfg["TOTAL_TIMESTEPS"]}']:
            row=next(r for r in evaluation['rows'] if r['seed']==seed and r['policy']==label)
            with np.load(out/'eval'/f'{task}_{seed}_{label}.npz') as z:
                assert z['rewards'].shape==(1000,7)
                assert np.array_equal(z['rewards'].sum(axis=0),row['returns_by_agent'])
                assert np.flatnonzero(z['dones']).tolist()==[999]
                discounted[(seed,label)]=(z['rewards']*np.power(cfg['GAMMA'],np.arange(1000))[:,None]).sum(0)
                if task=='cleanup':
                    assert np.array_equal((z['actions']==8).sum(axis=0),row['clean_actions_by_agent'])
            matched.append(row)
        a,b=matched
        initial.append(a['returns_by_agent']);trained.append(b['returns_by_agent'])
        if task=='cleanup':
            clean_initial.append(a['clean_actions_by_agent']);clean_trained.append(b['clean_actions_by_agent'])
        table.append(f'<tr><td>{seed}</td><td>{sum(a["returns_by_agent"]):.0f}</td><td>{sum(b["returns_by_agent"]):.0f}</td></tr>')
    a,b=np.asarray(initial),np.asarray(trained)
    row=dict(task=task,training_seconds=result['elapsed_seconds'],training_seed=cfg['SEED'],
             evaluation_worlds=len(a),mean_initial_team_return=float(a.sum(1).mean()),
             mean_trained_team_return=float(b.sum(1).mean()),
             mean_return_change_by_agent=(b-a).mean(0).tolist(),
             paired_team_return_changes=(b-a).sum(1).tolist())
    discounted_initial=np.stack([discounted[(s,'initial')] for s in evaluation['seeds']]).mean(0)
    discounted_trained=np.stack([discounted[(s,f'trained_{cfg["TOTAL_TIMESTEPS"]}')] for s in evaluation['seeds']]).mean(0)
    row.update(gamma=cfg['GAMMA'],mean_discounted_initial_by_agent=discounted_initial.tolist(),
               mean_discounted_trained_by_agent=discounted_trained.tolist(),
               mean_discounted_change_by_agent=(discounted_trained-discounted_initial).tolist())
    if task=='cleanup':
        row.update(mean_initial_clean_attempts=float(np.mean(clean_initial)),
                   mean_trained_clean_attempts=float(np.mean(clean_trained)))
    summary.append(row)
    for av,bv in zip(a.sum(1),b.sum(1)):
        ax.plot([0,1],[av,bv],'-o',alpha=.65)
    ax.set_xticks([0,1],['Initialization','Final policy']);ax.set_title(task)
    ax.set_ylabel('Team return (descriptive, not training objective)');ax.grid(alpha=.2)
    sections.append(f'''<section><h2>{task}</h2><p>זמן הידור ואימון: {result['elapsed_seconds']:.1f} שניות. ממוצע סכום התגמולים בהערכה: {row['mean_initial_team_return']:.1f} באתחול, {row['mean_trained_team_return']:.1f} אחרי האימון. הסכום משמש לתיאור בלבד, לא לתגמול ולא לבחירת המדיניות.</p><table><thead><tr><th>זרע הערכה</th><th>אתחול</th><th>אחרי אימון</th></tr></thead><tbody>{''.join(table)}</tbody></table><p><a href="eval/{task}.json">תוצאות לכל סוכן</a> · <a href="{task}_protocol.json">הגדרות</a></p></section>''')
fig.savefig(out/'paired_returns.png',dpi=150);plt.close(fig)
ecology_file=out/'eval_ecology/harvest_open.json'
if ecology_file.exists():
    ecology=json.loads(ecology_file.read_text())
    ecological_summary=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for label in ['initial',f'trained_{plan["training_steps_per_task"]}']:
        stocks=[];returns=[];zero_steps=[]
        for seed in plan['evaluation_seeds']:
            with np.load(out/'eval_ecology'/f'harvest_open_{seed}_{label}.npz') as z, np.load(out/'eval'/f'harvest_open_{seed}_{label}.npz') as old:
                assert np.array_equal(z['actions'],old['actions'])
                assert np.array_equal(z['rewards'],old['rewards'])
                stock=z['apples_before_step'];stocks.append(stock)
                returns.append(z['rewards'].sum(1))
                zero=np.flatnonzero(stock==0)
                if len(zero):
                    zero_steps.append(int(zero[0]));assert np.all(stock[zero[0]:]==0)
        stocks=np.asarray(stocks);returns=np.asarray(returns)
        axes[0].plot(stocks.mean(0),label=label)
        axes[1].plot(returns.cumsum(1).mean(0),label=label)
        ecological_summary.append(dict(policy=label,zero_stock_episodes=len(zero_steps),
            first_zero_steps=zero_steps,mean_final_stock=float(stocks[:,-1].mean()),
            mean_team_return_per_200_steps=[float(returns[:,i:i+200].sum(1).mean()) for i in range(0,1000,200)]))
    for ax,title in zip(axes,['Remaining apples (mean of eight episodes)','Cumulative team return']):
        ax.set_title(title);ax.set_xlabel('Step');ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'harvest_ecology.png',dpi=150);plt.close(fig)
    (out/'ecology_summary.json').write_text(json.dumps(ecological_summary,indent=2))
    a,b=ecological_summary
    sections.append(f'''<section><h2>לאן נעלם התגמול ב־Harvest?</h2><p>בשחזור של אותם מסלולי הערכה, נשמרו גם ספירות המשאב. הפעולות והתגמולים נבדקו ונמצאו זהים לפלט המקורי. מלאי התפוחים הגיע לאפס ב־{b['zero_stock_episodes']} מתוך שמונה אפיזודות של המדיניות המאומנת, לעומת {a['zero_stock_episodes']} באתחול. אחרי שהמלאי הגיע לאפס, הוא נשאר אפס עד סיום האפיזודה.</p><img src="harvest_ecology.png" alt="Resource stock and cumulative reward over time"><p>זו עדות לדלדול המשאב במסלולים האלה. היא אינה מוכיחה כוונה אנוכית, העדפה פנימית או מה יקרה תחת אלגוריתם אחר. <a href="ecology_summary.json">המדדים</a>.</p></section>''')
harvest=next(r for r in summary if r['task']=='harvest_open')
di=sum(harvest['mean_discounted_initial_by_agent']);dt=sum(harvest['mean_discounted_trained_by_agent'])
sections.append(f'''<section class="note"><h2>אבל האם הלמידה עצמה נכשלה?</h2><p>חשוב להפריד בין תגמול כולל לאורך 1,000 צעדים לבין תגמול מהוון. עם מקדם ההיוון של האימון, γ={harvest['gamma']}, סכום התגמולים המהוונים הממוצע ב־Harvest השתנה מ־{di:.2f} ל־{dt:.2f}. השינוי האישי הממוצע חיובי אצל {sum(v>0 for v in harvest['mean_discounted_change_by_agent'])} מתוך שבעת הסוכנים. זהו מדד הערכה שמחושב מהתגמולים האישיים, ללא שינוי בתגמול או אימון נוסף.</p><p>כלומר: אפשר ללמוד לאסוף מוקדם יותר ולשפר את התשואה המהוונת, ובה בעת לרוקן משאב ולפגוע בתשואה הכוללת. לכן הירידה בתגמול הכולל אינה לבדה ראיה לכישלון האופטימיזציה. שינוי אופק ההיוון הוא ניסוי המשך אפשרי לפני הוספת העדפה חברתית; עדיין לא בדקנו אם הוא פותר את הדלדול.</p></section>''')
sections.append('''<section><h2>האם המאמר מצא משהו שונה?</h2><p>בטבלה 4 של <a href="https://arxiv.org/html/2503.14576v3">SocialJax</a> מופיע גם אצל המחברים תגמול אפס ל־Clean Up בתנאי התגמול האישי. לכן אפס אצלנו תואם איכותית כישלון מוכר של קו הבסיס. אין כאן שחזור מספרי מלא: התקציב, האצווה והערכת המדיניות שונים. אין להסיק מכך שכל למידה מתגמול אישי תיכשל, או שתגמול חברתי הוא האפשרות היחידה. <a href="paper_comparison.json">תיעוד ההשוואה</a>.</p></section>''')
(out/'summary.json').write_text(json.dumps(summary,indent=2))
(out/'verification.json').write_text(json.dumps(dict(status='passed',
    training_runs=len(summary),training_seeds=[plan['training_seed']],
    primary_evaluation_episodes=len(plan['evaluation_seeds'])*len(summary)*2,
    additional_diagnostic_replays=len(plan['evaluation_seeds'])*2 if ecology_file.exists() else 0,
    checks=['Effective social reward flags disabled','Separate networks and optimizer step counts',
            'Fixed checkpoint hashes match evaluation','Evaluation rewards match saved per-agent returns',
            'Exactly one terminal step at index 999 per episode','Cleaning attempts match actions',
            'Ecological replay actions and rewards identical to original evaluation',
            'Zero resource stock stays zero through remaining preterminal states'],
    limitation='Diagnostic replays are repeated trajectories, not additional independent samples.'),indent=2))
html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>אימון מתגמול אישי — SocialJax</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f2f5fa;color:#162538;font:18px/1.8 Arial;margin:0}main{max-width:900px;margin:auto;padding:18px}section{background:white;padding:20px;border-radius:12px;margin:16px 0}h1{font-size:28px;line-height:1.4}h2{font-size:23px}a{color:#0755a0;overflow-wrap:anywhere}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:16px}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:right}.note{background:#fff0c2}</style><main><h1>שתי משימות, תגמול אישי בלבד</h1><section class="note"><p><b>בדיקת למידה בתקציב מותאם, לא שחזור מלא של המאמר.</b> לכל משימה 800 אלף צעדי סביבה, 800 אפיזודות, שבע רשתות נפרדות וזרע אימון אחד. נבדקה המדיניות הסופית מול האתחול בשמונה זרעי הערכה שנקבעו מראש. אין תגמול חברתי ואין בחירת מדיניות לפי רווח קבוצתי.</p><p>זרעי ההערכה מודדים שונות בסביבות הבדיקה; הם אינם תחליף לזרעי אימון נוספים. ניקוי או שיפור בתוצאה הקבוצתית אינם כשלעצמם ראיה לאלטרואיזם.</p></section><section><h2>מה שונה מהמאמר?</h2><p>מספר הסביבות המקבילות הוקטן מ־256 לשמונה, ומספר האצוות לעדכון מ־500 ל־16. קצב הלמידה דועך לאורך התקציב המקוצר. במאמר מופיעים 300 מיליון צעדים. נשמר קוד האלגוריתם המקורי בגרסת השחזור, כולל מגבלת חפיפת הסוכנים שעליה דיווחו המחברים.</p><p>לרשת המקורית אין זיכרון מפורש של שותפים או אפיזודות. הניסוי אינו מכריע אם סוכנים יכולים ללמוד הדדיות במשחק חוזר. המשימות מופשטות ואינן סימולציית טיסה.</p></section><section><h2>השוואה על סביבות הערכה משותפות</h2><img src="paired_returns.png" alt="Paired evaluation returns by task and seed"></section>SECTIONS<section><p><a href="experiment_plan.json">תוכנית הניסוי</a> · <a href="summary.json">סיכום מספרי</a> · <a href="../socialjax_official_smoke_v1/index.html">התקנה ובדיקות השחזור</a> · <a href="https://arxiv.org/html/2503.14576v3">מאמר SocialJax</a></p></section></main></html>'''
(out/'index.html').write_text(html.replace('SECTIONS',''.join(sections)).replace('800 אלף',f"{plan['training_steps_per_task']:,}").replace('800 אפיזודות',f"{plan['training_steps_per_task']//1000:,} אפיזודות"),encoding='utf-8')
print(json.dumps(summary))
