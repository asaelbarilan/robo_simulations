"""All eight prespecified worlds, paired frozen-policy selection comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from graph_ipd_evaluation_metrics import world_metrics
ROOT=Path(__file__).resolve().parents[1]/'examples';OUT=ROOT/'graph_ipd_eval5000_comparison_v1'
SEEDS=list(range(10000,10008));results={};fig,axes=plt.subplots(2,2,figsize=(11,8))
milestone=json.loads((ROOT/'graph_ipd_milestone5000_v1/result.json').read_text())
probe=json.loads((ROOT/'graph_ipd_policy_probe5000_v1/result.json').read_text())
for row,condition in enumerate(['original','corrected']):
    modes={};audits={}
    for mode in ['self','random']:
        path=ROOT/f'graph_ipd_eval5000_{condition}_{mode}_v1'
        audit=json.loads((path/'result.json').read_text());protocol=json.loads((path/'protocol.json').read_text())
        assert protocol['seeds']==SEEDS and protocol['steps']==1000 and protocol['mode']==mode
        assert protocol['checkpoint_sha256']==milestone['summaries'][condition]['checkpoint_sha256']
        assert not protocol['learning'] and not audit['plumbing_only']
        assert [w['seed'] for w in audit['worlds']]==SEEDS
        assert all(w['policy_unchanged'] and len(w['actors'])==64 for w in audit['worlds'])
        audits[mode]=audit;modes[mode]=[world_metrics(path/f'world{seed}',1000) for seed in SEEDS]
    for a,b in zip(audits['self']['worlds'],audits['random']['worlds']):
        assert all(x['policy_sha256']==y['policy_sha256'] for x,y in zip(a['actors'],b['actors']))
    coop={k:np.array([w['cooperative_fraction'] for w in v]) for k,v in modes.items()}
    returns={k:np.array([[a['private_return'] for a in w['agents']] for w in v]) for k,v in modes.items()}
    rate={k:np.array([[a['private_payoff_per_interaction'] for a in w['agents']] for w in v]) for k,v in modes.items()}
    delta=returns['self']-returns['random'];agent_delta=delta.mean(axis=0)
    counts=dict(positive=int((agent_delta>1e-8).sum()),negative=int((agent_delta< -1e-8).sum()),equal=int((abs(agent_delta)<=1e-8).sum()))
    summary=dict(cooperation_learned_matching_mean=float(coop['self'].mean()),cooperation_random_matching_mean=float(coop['random'].mean()),cooperation_paired_world_differences=(coop['self']-coop['random']).tolist(),mean_private_return_difference_per_player=float(delta.mean()),per_player_mean_private_return_difference=agent_delta.tolist(),per_player_mean_payoff_per_interaction_difference=(rate['self']-rate['random']).mean(axis=0).tolist(),players_by_mean_return_difference=counts,players_with_lower_mean_payoff_per_interaction=int(((rate['self']-rate['random']).mean(axis=0)<-1e-8).sum()))
    groups={}
    categories=probe['results'][condition+'5000']['actors']
    for category in ['always_greedy_C','always_greedy_D','history_conditional']:
        ids=[a['agent'] for a in categories if a['category']==category]
        groups[category]=dict(player_count=len(ids),means={mode:{key:float(np.mean([w['agents'][i][key] for w in modes[mode] for i in ids])) for key in ['private_return','interactions','cooperative_fraction','private_payoff_per_interaction']} for mode in ['self','random']})
    results[condition]=dict(summary=summary,worlds=modes,exploratory_policy_groups=groups,private_return_differences_by_world_and_player=delta.tolist())
    for i in range(8):axes[row,0].plot([0,1],[coop['random'][i],coop['self'][i]],'o-',alpha=.6)
    axes[row,0].set(xticks=[0,1],xticklabels=['Random partners','Learned selection'],ylim=(0,1),ylabel='Cooperative action fraction',title=condition+' — paired evaluation worlds')
    axes[row,1].bar(range(32),agent_delta,color=['#2875b5' if v>=0 else '#bb5533' for v in agent_delta]);axes[row,1].axhline(0,color='black',lw=.8)
    axes[row,1].set(xlabel='Player ID',ylabel='Mean private return difference',title='Learned selection minus random; 8 worlds')
fig.tight_layout();OUT.mkdir(exist_ok=True);fig.savefig(OUT/'comparison.png',dpi=160)
result=dict(status='All32 evaluation worlds complete; one trained population per condition',training_round=5000,training_seed=0,evaluation_seeds=SEEDS,conditions=results,limitations=['Eight evaluation worlds are not eight training seeds','Fixed-policy evaluation, not continued adaptation','No cross-training-seed partner transfer yet','Payoff and cooperation population aggregates are algebraically dependent','Observed cost accounting does not prove causal long-run sacrifice'])
(OUT/'result.json').write_text(json.dumps(result,indent=2))
sections=''
for k,v in results.items():
 s=v['summary'];c=s['players_by_mean_return_difference'];g=v['exploratory_policy_groups'];title='הקוד המקורי' if k=='original' else 'שני התיקונים'
 sections+=f'''<section><h2>{title}</h2><p>ממוצע פעולות משתפות: <b>{s['cooperation_learned_matching_mean']:.1%}</b> עם בחירת שותפים שנלמדה, לעומת <b>{s['cooperation_random_matching_mean']:.1%}</b> עם בחירה אקראית.</p><p>ההפרש הממוצע בתשלום האישי המצטבר לשחקן על פני 1,000 סבבים: <bdi dir="ltr">{s['mean_private_return_difference_per_player']:.2f}</bdi>, לטובת בחירת שותפים שנלמדה כאשר המספר חיובי.</p><p>מבין 32 השחקנים, לפי ההפרש הממוצע על שמונת עולמות ההערכה: {c['positive']} קיבלו תשלום אישי גבוה יותר, {c['negative']} נמוך יותר, ו־{c['equal']} ללא שינוי. זו התפלגות בתוך האוכלוסייה שנבדקה, לא אומדן לכל הסוכנים האפשריים.</p><p>כאשר מנרמלים את התשלום למפגש יחיד, אצל {s['players_with_lower_mean_payoff_per_interaction']} שחקנים הממוצע נמוך יותר עם בחירה נלמדת. לכן חשוב להבחין בין תשלום מצטבר על פני זמן לבין תשלום לכל מפגש.</p><p>בדיקה אבחונית נוספת: השחקנים שבוחרים לא לשתף בכל היסטוריה, מלבד חקירה אקראית, השתתפו בממוצע ב־{g['always_greedy_D']['means']['self']['interactions']:.0f} מפגשים, שמתוכם 1,000 יזמו בעצמם. השחקנים שבוחרים לשתף בכל היסטוריה השתתפו בכ־{g['always_greedy_C']['means']['self']['interactions']:.0f} מפגשים. בבחירה אקראית הציפייה היא כ־2,000 מפגשים לשחקן.</p></section>'''
(OUT/'index.html').write_text(f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>הערכת מדיניות מסבב 5000</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:900px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}.note{{background:#fff0c2}}</style><main><h1>האם בחירת השותפים שנלמדה עוזרת?</h1><section class="note"><b>הערכה של מדיניות קפואה מנקודת השמירה שנקבעה מראש: 5,000 סבבי אימון.</b><p>לכל אחת משתי אוכלוסיות האימון נבדקו שמונה זרעי סביבה, 1,000 סבבים בכל אחד, בשני תנאי בחירת שותפים. בסך הכול 32 עולמות הערכה. יש עדיין רק זרע אימון אחד לכל תנאי.</p></section>{sections}<section><h2>התפלגות התוצאות</h2><img src="comparison.png" alt="השוואה מזווגת בין בחירת שותפים אקראית ונלמדת והתפלגות השינוי בתשלום האישי"><p><a href="comparison.png">הגרף בגודל מלא</a></p></section><section><h2>מה נשמר קבוע?</h2><p>כל 64 הרשתות נשארו קפואות. טביעות האצבע של המדיניות תואמות בין התנאים, והתשלומים נבדקו מול מטריצת התגמול האישי בכל שורה. ההבדל הוא שימוש בבורר שנלמד לעומת דגימת שותף אחידה. כל שמונת הזרעים שנקבעו מראש נכללו.</p></section><section><h2>מה עדיין לא הוכח?</h2><p><b>יש כאן ראיה מוגבלת לתועלת של בחירת שותפים שנלמדה מתוך תגמול אישי בלבד.</b> היא אינה מספיקה כדי לטעון להופעה יציבה של אלטרואיזם. ניתוח קבוצות המדיניות ומספר המפגשים הוא אבחון נוסף לאחר התוצאה, ולא מבחן השערה שנקבע מראש.</p><p>ההשוואה מודדת את השפעת בחירת השותפים באוכלוסיות האלה, באמצעות החלפת הבורר בזמן ההערכה. זו אינה עדיין השוואה מול אוכלוסייה שאומנה מלכתחילה עם בחירת שותפים אקראית. היא אינה מוכיחה שתוצאת הלמידה חוזרת בזרעי אימון אחרים, שהמדיניות מסתגלת לשותף חדש, או שקיימת העדפה אלטרואיסטית פנימית.</p><p>התשלום הקבוצתי הממוצע לפעולה קשור אלגברית לשיעור שיתוף הפעולה. מספר המפגשים של כל שחקן משתנה, ולכן מוצגים גם תשלומים אישיים מצטברים וגם נתונים לכל מפגש בקובץ המפורט.</p><p>צריך עדיין להעריך נקודות שמירה מאוחרות, אוכלוסיות מזרעי אימון נוספים, והחלפת שותפים. האימון הארוך נמשך. המשחק אינו סימולציית רחפנים ללא תקשורת.</p><p><a href="result.json">כל המדדים האישיים ונתוני שמונת העולמות</a> · <a href="../graph_ipd_milestone5000_v1/index.html">עקומת האימון עד נקודת השמירה</a> · <a href="../../docs/graph_ipd_policy_evaluation_protocol.json">פרוטוקול ההערכה</a></p></section></main></html>''',encoding='utf-8')
print(json.dumps({k:v['summary'] for k,v in results.items()}))
