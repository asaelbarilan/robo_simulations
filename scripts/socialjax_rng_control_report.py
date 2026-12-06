"""Report a complete three-seed RNG control; retain untrained-policy results."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--budget',type=int,choices=[800000,8000000],required=True)
budget = parser.parse_args().budget
ROOT = Path(__file__).resolve().parents[1]
out = ROOT/f'examples/socialjax_rng_control_{budget}_v1'
plan = json.loads((out/'plan.json').read_text())
progress = json.loads((out/'progress.json').read_text())
assert plan['seeds'] == [30,31,32] and plan['budget'] == budget
assert progress['status'] == 'completed'
assert progress['completed'] == [f'socialjax_private_{budget}_seed{s}_v1' for s in plan['seeds']]
records = []
for seed,name in zip(plan['seeds'],progress['completed']):
    for script in ['verify_socialjax_rng_identity.py','socialjax_rng_control_analysis.py']:
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--run',name],check=True,capture_output=True,text=True)
    data = json.loads((ROOT/'examples'/name/'eval_rng_shared/paired_analysis.json').read_text())
    records.append(dict(seed=seed,directory=name,**data))
labels = ['initial',f'trained_{budget}']
aggregates = {}
fig,axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax,label in zip(axes,labels):
    aggregates[label] = {}
    for x,mode in enumerate(['independent','shared']):
        vals = [r['summary'][label][mode]['mean_team_return'] for r in records]
        agreements = [r['summary'][label][mode]['mean_pairwise_action_agreement'] for r in records]
        positive_worlds = sum(row['conditions'][mode]['team_return']>0 for r in records for row in r['rows'] if row['policy']==label)
        aggregates[label][mode] = dict(seed_mean_team_returns=vals,mean_team_return=float(np.mean(vals)),
                                       positive_worlds=positive_worlds,total_worlds=24,
                                       positive_world_ids=sorted({row['world'] for r in records for row in r['rows'] if row['policy']==label and row['conditions'][mode]['team_return']>0}),
                                       mean_action_agreement=float(np.mean(agreements)))
        ax.bar(x,np.mean(vals),color=['#829db6','#245d87'][x],alpha=.8)
        ax.scatter([x-.06,x,x+.06],vals,c=['#a64712','#222222','#6c3ca0'],zorder=3)
    ax.set(xticks=[0,1],xticklabels=['Independent draws','Shared draws'],
           title='Initial policies' if label=='initial' else f'Trained {budget:,} steps',ylabel='Mean team return over 8 worlds')
maximum = max(v for policy in aggregates.values() for condition in policy.values()
              for v in condition['seed_mean_team_returns'])
axes[0].set_ylim(0, max(1., maximum*1.1))
fig.tight_layout()
fig.savefig(out/'comparison.png',dpi=160)
result=dict(status='Completed three-seed sampling control at fixed budget',budget=budget,
            aggregates=aggregates,records=records,
            independent_training_seeds=3,verified_identity_traces=48,verified_environment_key_pairs=48,
            limits=plan['limitations']+['Not a budget comparison; longer-budget study reported separately',
                'Identical action draws are a coordination device; agreement itself is not helpful behavior',
                'Initialization results are essential controls; rare positive worlds do not establish robust learned cooperation'])
(out/'result.json').write_text(json.dumps(result,indent=2))
sections=''
for label,title in zip(labels,['לפני אימון','אחרי אימון']):
    sections+=f'<section><h2>{title}</h2>'
    for mode,description in [('independent','דגימות נפרדות לכל סוכן'),('shared','אקראיות משותפת בין הסוכנים')]:
        a=aggregates[label][mode]
        values=', '.join(f'{v:.3f}' for v in a['seed_mean_team_returns'])
        sections+=f'<p><b>{description}:</b> תגמול קבוצתי ממוצע {a["mean_team_return"]:.3f}. ממוצעי שלושת הזרעים: <bdi dir="ltr">{values}</bdi>. תגמול חיובי ב־{a["positive_worlds"]} מתוך 24 הרצות הערכה. מזהי העולמות שבהם התקבל תגמול חיובי: <bdi dir="ltr">{a["positive_world_ids"]}</bdi>. שיעור הסכמה בין פעולות זוגות סוכנים: {a["mean_action_agreement"]:.1%}.</p>'
    sections+='</section>'
html=f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>בקרת אקראיות משותפת</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:900px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}</style><main><h1>האם אופן ההגרלה משנה את התיאום?</h1><section><p>CleanUp: שלושה זרעי אימון, {budget:,} צעדים בכל אימון, שבעה סוכנים עם תגמול אישי בלבד. כל מדיניות נבדקה באותם שמונה עולמות בכל אחד משלושת הזרעים, ללא למידה בזמן ההערכה. נשמרה גם מדיניות האתחול שלא אומנה.</p><p>בכל צעד השווינו דגימות נפרדות מול שימוש באותו מפתח אקראי לדגימת פעולות הסוכנים. כל שבע פיצולי המפתחות נשמרו: רצף האקראיות של הסביבה נשאר זהה, גם כשהפעולות והמצבים בהמשך השתנו. זהו שינוי במתאם בין הדגימות, לא הוספת תגמול חברתי.</p></section>{sections}<section><img src="comparison.png" alt="תגמול לפני ואחרי אימון תחת שתי שיטות דגימה"><p><a href="comparison.png">הגרף בגודל מלא</a>. הנקודות הן ממוצעי שלושת זרעי האימון, לא 24 אימונים עצמאיים.</p></section><section><h2>מה אפשר להסיק?</h2><p>שינוי בתוצאה עקב הדגימה מעיד על רגישות להנחת תיאום. כדי לייחס שיפור ללמידה, צריך להשוות גם למדיניות הלא־מאומנת תחת אותו כלל דגימה. הסכמה גבוהה בין פעולות אינה כשלעצמה עזרה, והצלחה נדירה אינה מוכיחה שיתוף פעולה יציב.</p><p>אומתו בדיוק 48 מסלולי בסיס ו־48 זוגות של רצפי אקראיות סביבתית. זו אינה הוכחה להעדפה אלטרואיסטית, לתקשורת בין הסוכנים או להתנהגות רחפנים פיזיים. השוואת תקציבי האימון היא ניסוי נפרד.</p><p><a href="result.json">כל התגמולים האישיים והעולמות</a> · <a href="../../docs/socialjax_cleanup_reward_discovery_audit.json">מקור הבקרה והפרוטוקול</a> · <a href="../private_reward_index.html">העמוד המרכזי</a></p></section></main></html>'''
(out/'index.html').write_text(html,encoding='utf-8')
print(json.dumps(aggregates,indent=2))
