"""Separate matching during learning from matching during frozen evaluation."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from graph_ipd_evaluation_metrics import world_metrics
parser=argparse.ArgumentParser()
parser.add_argument('--round',type=int,choices=[5000,20000,50000,100000,200000],default=5000)
ROUND=parser.parse_args().round
ROOT=Path(__file__).resolve().parents[1]/'examples';OUT=ROOT/f'graph_ipd_training_control{ROUND}_v1'
SEEDS=list(range(10000,10008));result={};fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,condition in zip(axes,['original','corrected']):
    paths={'LL':ROOT/f'graph_ipd_eval{ROUND}_{condition}_self_v1','LR':ROOT/f'graph_ipd_eval{ROUND}_{condition}_random_v1',
           'RR':ROOT/f'graph_ipd_randomtrained_eval{ROUND}_{condition}_v1'}
    worlds={};audits={}
    for label,path in paths.items():
        protocol=json.loads((path/'protocol.json').read_text());audit=json.loads((path/'result.json').read_text())
        expected_mode='self' if label=='LL' else 'random'
        assert protocol['mode']==expected_mode and protocol['steps']==1000 and protocol['seeds']==SEEDS
        assert not protocol['learning'] and not audit['plumbing_only']
        assert [w['seed'] for w in audit['worlds']]==SEEDS
        assert all(w['policy_unchanged'] and len(w['actors'])==64 for w in audit['worlds'])
        training=ROOT/(f'graph_ipd_random_long_{condition}_v1' if label=='RR' else f'graph_ipd_long_{condition}_v1')
        assert protocol['checkpoint_sha256']==hashlib.sha256((training/f'policy_rep0_round{ROUND}.pt').read_bytes()).hexdigest()
        if label=='RR':assert json.loads((training/'provenance.json').read_text())['matching_during_training']=='uniform_random'
        audits[label]=audit;worlds[label]=[world_metrics(path/f'world{s}',1000) for s in SEEDS]
    for a,b in zip(audits['LL']['worlds'],audits['LR']['worlds']):
        assert [p['policy_sha256'] for p in a['actors']]==[p['policy_sha256'] for p in b['actors']]
    coop={k:np.array([w['cooperative_fraction'] for w in v]) for k,v in worlds.items()}
    returns={k:np.array([[a['private_return'] for a in w['agents']] for w in v]) for k,v in worlds.items()}
    summary={k:dict(cooperation=float(v.mean()),mean_private_return=float(returns[k].mean())) for k,v in coop.items()}
    contrasts={}
    for a,b in [('LL','RR'),('LR','RR'),('LL','LR')]:
        d=returns[a]-returns[b];mean=d.mean(axis=0)
        contrasts[f'{a}_minus_{b}']=dict(cooperation_difference_by_world=(coop[a]-coop[b]).tolist(),
            mean_private_return_difference=float(d.mean()),player_mean_private_return_differences=mean.tolist(),
            positive_players=int((mean>1e-8).sum()),negative_players=int((mean< -1e-8).sum()))
    result[condition]=dict(summary=summary,contrasts=contrasts,worlds=worlds)
    ax.bar(range(3),[summary[k]['cooperation'] for k in ['LL','LR','RR']],color=['#2875b5','#6a94b5','#ad7845'])
    for i,k in enumerate(['LL','LR','RR']):ax.scatter([i]*8,coop[k],color='black',s=10)
    ax.set(title=condition,xticks=range(3),xticklabels=['Learn / Learn','Learn / Random','Random / Random'],ylim=(0,1),ylabel='Cooperative action fraction')
OUT.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160)
(OUT/'result.json').write_text(json.dumps(dict(status=f'Completed frozen{ROUND} training-regime comparison',training_round=ROUND,conditions=result,
    definitions={'LL':'learned matching in training and evaluation','LR':'learned matching in training, uniform matching in evaluation','RR':'uniform matching in training and evaluation'},
    limits=['One training seed per condition and regime','Eight evaluation worlds are not independent training seeds','Early fixed checkpoint, not convergence','Full learning-regime contrast changes experience distribution; not causal mediation or intrinsic preferences','Global history access remains']),indent=2))
sections='<section><h2>איך לקרוא את ההשוואה?</h2><p>יש כאן שלוש בדיקות: מערכת שלומדת לבחור שותפים וממשיכה לבחור אותם בהערכה; אותם שחקנים מול שותפים אקראיים; ושחקנים שאומנו מלכתחילה עם שותפים אקראיים. ההבדלים בתשלום האישי ובשיתוף הפעולה מוצגים לכל תנאי בנפרד.</p><p>זרע אימון אחד בכל מסלול ותנאי. שמונת עולמות ההערכה אינם שמונה אימונים עצמאיים. אין להסיק התכנסות או מניע אלטרואיסטי, ואין להעתיק מסקנות מנקודת שמירה אחרת.</p></section>'
for condition,data in result.items():
    name='הקוד המקורי' if condition=='original' else 'שני התיקונים';s=data['summary']
    sections+=f'<section><h2>{name}</h2>'
    for k,label in [('LL','בחירה נלמדת באימון ובהערכה'),('LR','בחירה נלמדת באימון, אקראית בהערכה'),('RR','בחירה אקראית באימון ובהערכה')]:
        sections+=f'<p><b>{label}:</b> {s[k]["cooperation"]:.1%} פעולות משתפות. תשלום אישי מצטבר ממוצע לשחקן: <bdi dir="ltr">{s[k]["mean_private_return"]:.2f}</bdi>.</p>'
    for contrast,description in [('LL_minus_RR','בחירה נלמדת תמיד לעומת אקראית תמיד'),('LR_minus_RR','השוואת השחקנים כאשר כולם נבחנים מול שותפים אקראיים'),('LL_minus_LR','אותה אוכלוסייה: בחירה נלמדת לעומת אקראית בהערכה')]:
        c=data['contrasts'][contrast]
        sections+=f'<p><b>{description}:</b> הפרש תשלום אישי ממוצע <bdi dir="ltr">{c["mean_private_return_difference"]:+.2f}</bdi>. מתוך 32 זהויות: {c["positive_players"]} השתפרו ו־{c["negative_players"]} ירדו, בממוצע על העולמות.</p>'
    sections+='</section>'
(OUT/'index.html').write_text('''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>בחירת שותפים בזמן הלמידה</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}main{max-width:900px;margin:auto;padding:18px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}img{width:100%}a{color:#0755a0;overflow-wrap:anywhere}</style><main><h1>מה משתנה כשבחירת השותפים נלמדת מההתחלה?</h1><section><p>כל המודלים מנקודת '''+f'{ROUND:,}'+''' סבבים שנקבעה מראש. כל התגמולים אישיים. זרע אימון אחד לכל מסלול ותנאי, ושמונה עולמות הערכה של 1,000 סבבים. אין עדכוני משקלים בזמן ההערכה.</p></section>'''+sections+'''<section><img src="comparison.png" alt="שלוש השוואות בין בחירת שותפים באימון ובהערכה"><p><a href="comparison.png">הגרף בגודל מלא</a>. בכל תווית: קודם תנאי האימון, ואז תנאי ההערכה.</p></section><section><h2>למה צריך שלושה תנאים?</h2><p>השוואת בחירה נלמדת תמיד מול בחירה אקראית תמיד בוחנת את כל תהליך הלמידה וההפעלה. כאשר שני סוגי השחקנים נבחנים עם שותפים אקראיים, אפשר לראות מה השתנה במדיניות השחקנים תחת כלל מפגש משותף. השוואת אותה מדיניות עם שני בוררים בוחנת את ההשפעה של בחירת השותפים בזמן ההערכה.</p><p>אלה אינן שלוש ראיות עצמאיות: חלקן משתמשות באותם מודלים ונתונים. אין להסיק מהן מניע אלטרואיסטי, התכנסות, או תוצאה כללית על אוכלוסיות אחרות. משחק זה עדיין משתמש במידע גלובלי על היסטוריות.</p><p><a href="result.json">תשלומים אישיים וכל ההפרשים</a> · <a href="../../docs/graph_ipd_random_training_protocol.json">פרוטוקול האימון והאימות</a> · <a href="../private_reward_index.html">העמוד המרכזי</a></p></section></main></html>''',encoding='utf-8')
print(json.dumps({k:v['summary'] for k,v in result.items()}))
