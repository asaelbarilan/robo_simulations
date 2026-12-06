"""Complete fixed-milestone evaluation, preserving individual material outcomes."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from graph_ipd_evaluation_metrics import world_metrics
p=argparse.ArgumentParser();p.add_argument('--round',type=int,choices=[20000,50000,100000,200000],required=True)
ROUND=p.parse_args().round
ROOT=Path(__file__).resolve().parents[1]/'examples';OUT=ROOT/f'graph_ipd_eval{ROUND}_comparison_v1'
SEEDS=list(range(10000,10008));results={};fig,axes=plt.subplots(2,2,figsize=(11,8))
milestone=json.loads((ROOT/f'graph_ipd_milestone{ROUND}_v1/result.json').read_text())
for row,condition in enumerate(['original','corrected']):
    modes={};audits={}
    for mode in ['self','random']:
        src=ROOT/f'graph_ipd_eval{ROUND}_{condition}_{mode}_v1'
        protocol=json.loads((src/'protocol.json').read_text());audit=json.loads((src/'result.json').read_text())
        assert protocol['mode']==mode and protocol['seeds']==SEEDS and protocol['steps']==1000
        assert protocol['checkpoint_sha256']==milestone['summaries'][condition]['checkpoint_sha256']
        assert not protocol['learning'] and not audit['plumbing_only']
        assert [w['seed'] for w in audit['worlds']]==SEEDS
        assert all(w['policy_unchanged'] and len(w['actors'])==64 for w in audit['worlds'])
        audits[mode]=audit;modes[mode]=[world_metrics(src/f'world{s}',1000) for s in SEEDS]
    for a,b in zip(audits['self']['worlds'],audits['random']['worlds']):
        assert [x['policy_sha256'] for x in a['actors']]==[x['policy_sha256'] for x in b['actors']]
    coop={m:np.array([w['cooperative_fraction'] for w in worlds]) for m,worlds in modes.items()}
    returns={m:np.array([[a['private_return'] for a in w['agents']] for w in worlds]) for m,worlds in modes.items()}
    rate={m:np.array([[a['private_payoff_per_interaction'] for a in w['agents']] for w in worlds]) for m,worlds in modes.items()}
    delta=returns['self']-returns['random'];mean_delta=delta.mean(axis=0);rate_delta=(rate['self']-rate['random']).mean(axis=0)
    summary=dict(cooperation_learned=float(coop['self'].mean()),cooperation_random=float(coop['random'].mean()),
        cooperation_paired_world_differences=(coop['self']-coop['random']).tolist(),
        mean_private_return_delta=float(delta.mean()),mean_private_return_learned=float(returns['self'].mean()),mean_private_return_random=float(returns['random'].mean()),player_mean_private_return_deltas=mean_delta.tolist(),
        player_mean_payoff_per_interaction_deltas=rate_delta.tolist(),
        positive_players=int((mean_delta>1e-8).sum()),negative_players=int((mean_delta< -1e-8).sum()),
        lower_rate_players=int((rate_delta< -1e-8).sum()),
        positive_players_in_every_world=int((delta>1e-8).all(axis=0).sum()))
    results[condition]=dict(summary=summary,worlds=modes,private_return_differences_by_world_and_player=delta.tolist())
    for i in range(8):axes[row,0].plot([0,1],[coop['random'][i],coop['self'][i]],'o-',alpha=.5)
    axes[row,0].set(xticks=[0,1],xticklabels=['Random partners','Learned selection'],ylim=(0,1),ylabel='Cooperative action fraction',title=condition)
    axes[row,1].bar(range(32),mean_delta,color=['#2875b5' if v>=0 else '#bb5533' for v in mean_delta]);axes[row,1].axhline(0,color='black',lw=.8)
    axes[row,1].set(xlabel='Player ID',ylabel='Mean cumulative private-return difference',title='Learned selection minus random')
OUT.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160)
(OUT/'result.json').write_text(json.dumps(dict(status='Completed all32 frozen evaluation worlds; one training seed per condition',training_round=ROUND,conditions=results,
    limitations=['Evaluation worlds are not independent training populations','Evaluation-time selection ablation, not random-trained control','No learning during evaluation','Aggregate payoff and cooperation are algebraically dependent','No inference of intrinsic altruistic preference','No robotics/local-sensing result']),indent=2))
sections='<section><h2>תשלום מוחלט לעומת שיפור יחסי</h2><p>שיפור ביחס לבחירה אקראית אינו בהכרח תשלום חיובי. במשחק יש תשלום בסיס שלילי לכל מפגש, ומספר המפגשים משתנה בין שחקנים.</p>'
for condition,data in results.items():
    s=data['summary'];name='המקור' if condition=='original' else 'שני התיקונים'
    sections+=f'<p>{name}: התשלום המצטבר הממוצע לשחקן הוא <bdi dir="ltr">{s["mean_private_return_learned"]:.2f}</bdi> עם בחירה נלמדת ו־<bdi dir="ltr">{s["mean_private_return_random"]:.2f}</bdi> עם בחירה אקראית.</p>'
sections+='</section>'
for condition,data in results.items():
    s=data['summary'];name='הקוד המקורי' if condition=='original' else 'שני התיקונים'
    sections+=f'<section><h2>{name}</h2><p>פעולות משתפות: <b>{s["cooperation_learned"]:.1%}</b> בבחירה נלמדת, לעומת <b>{s["cooperation_random"]:.1%}</b> בבחירה אקראית.</p><p>הפרש התשלום האישי המצטבר, בממוצע לשחקן לאורך 1,000 סבבים: <bdi dir="ltr">{s["mean_private_return_delta"]:.2f}</bdi>. מספר חיובי הוא לטובת בחירה נלמדת.</p><p>בממוצע על שמונת העולמות: {s["positive_players"]} שחקנים הרוויחו יותר ו־{s["negative_players"]} פחות. אצל {s["positive_players_in_every_world"]} השיפור היה חיובי בכל שמונת העולמות. אצל {s["lower_rate_players"]} שחקנים התשלום למפגש היה נמוך יותר, גם אם התשלום המצטבר עלה.</p></section>'
(OUT/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>הערכת נקודת {ROUND:,}</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:900px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}</style><main><h1>המדיניות שנלמדה אחרי {ROUND:,} סבבים</h1><section><p>נקודת שמירה קבועה מראש, זרע אימון אחד לכל מסלול. שמונה עולמות הערכה בכל תנאי, 1,000 סבבים לעולם. כל 64 הרשתות נשארו קפואות ותואמות בין התנאים. התשלומים האישיים נבדקו מול כללי המשחק.</p></section>{sections}<section><img src="comparison.png" alt="שיעור שיתוף הפעולה והשינוי בתשלום האישי לכל שחקן"><p><a href="comparison.png">הגרף בגודל מלא</a></p></section><section><h2>גבולות המסקנה</h2><p>ההשוואה מחליפה רק את בחירת השותפים בזמן ההערכה. היא אינה השוואה מול סוכנים שאומנו מלכתחילה בבחירה אקראית; בקרת האימון הזו רצה בנפרד. שמונת עולמות ההערכה אינם שמונה זרעי אימון עצמאיים.</p><p>ההבדל בין תשלום מצטבר לתשלום למפגש חשוב, משום שסוכן יכול לקבל מספר שונה של הזמנות. שיעור שיתוף הפעולה והתשלום הקבוצתי הממוצע קשורים אלגברית, ולכן אינם שתי ראיות עצמאיות.</p><p>אין כאן עדיין הוכחה ליציבות בין אוכלוסיות, להעדפה אלטרואיסטית פנימית או להעברה לרחפנים ללא תקשורת.</p><p><a href="result.json">כל התוצאות האישיות</a> · <a href="../graph_ipd_eval5000_comparison_v1/index.html">הערכה בנקודת 5,000</a> · <a href="../graph_ipd_milestone{ROUND}_v1/index.html">עקומת האימון</a></p></section></main></html>''',encoding='utf-8')
print(json.dumps({k:v['summary'] for k,v in results.items()}))
