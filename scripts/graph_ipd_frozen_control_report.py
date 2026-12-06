"""Validate the paired no-learning control and render its measured comparison."""
from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]/'examples'
BASE=ROOT/'graph_ipd_original_loop_paper_pilot_v1'
REPLAY=ROOT/'graph_ipd_original_loop_paper_pilot_replay_v1'
FROZEN=ROOT/'graph_ipd_original_loop_paper_pilot_frozen_v1'
OUT=ROOT/'graph_ipd_frozen_control_v1';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(gzip.open(p/'summary_agent_raw.gz','rt')))
a,b=read(REPLAY/'result.json'),read(FROZEN/'result.json')
assert len(a['actors'])==len(b['actors'])==64
assert read(BASE/'effective_config.json')==read(REPLAY/'effective_config.json')==read(FROZEN/'effective_config.json')
assert rows(BASE)==rows(REPLAY),'Repeat did not reproduce recorded per-agent outcomes'
for name in ['actionpairs.npy','selections.npy','networks/nets.npy']:
    assert np.array_equal(np.load(BASE/name),np.load(REPLAY/name)),name
for x,y in zip(a['actors'],b['actors']):
    assert x['initial_parameters_sha256']==y['initial_parameters_sha256']
    assert x['changed_parameters'] and not y['changed_parameters']
    for kind in x['trace']:
        assert x['trace'][kind][0]==y['trace'][kind][0]
series={};fig,axs=plt.subplots(2,1,figsize=(7,7),sharex=True)
for name,path in [('Learning (original code)',REPLAY),('Frozen initial policies',FROZEN)]:
    data=rows(path);values=[]
    for r in data:
        reward=sum(float(r[k])*w for k,w in [('(D,D)',-.2),('(D,C)',.3),('(C,D)',-.3),('(C,C)',.2)])
        assert np.isclose(reward,float(r['sum_reward']))
    for step in sorted(set(int(r['step']) for r in data)):
        block=[r for r in data if int(r['step'])==step]
        n=sum(float(r[k]) for r in block for k in ['(D,D)','(D,C)','(C,D)','(C,C)'])
        assert n==6400
        values.append(dict(round=step+1,cooperation=sum(float(r[k]) for r in block for k in ['(C,D)','(C,C)'])/n,mean_payoff_per_action=sum(float(r['sum_reward']) for r in block)/n))
    series[name]=values
    axs[0].plot([v['round'] for v in values],[v['cooperation'] for v in values],label=name)
    axs[1].plot([v['round'] for v in values],[v['mean_payoff_per_action'] for v in values],label=name)
axs[0].set(ylabel='Cooperative action fraction',ylim=(0,1),title='Matched initialization; N=32; one seed; 1,000 rounds')
axs[0].legend();axs[1].set(xlabel='Round (100-round block end)',ylabel='Mean personal payoff per action')
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160)
result=dict(checks={'recorded_replay_outcomes_identical':True,'all_64_initial_parameter_hashes_match':True,'first_action_and_first_selection_per_actor_match':True,'all_64_frozen_parameter_sets_unchanged':True,'all_64_learning_parameter_sets_changed':True,'every_payoff_row_matches_private_game':True},series=series,limitations=['One seed, short budget, original code defects retained','Replay verifies recorded outcomes, not unrecorded complete distributed execution','Not a frozen evaluation of a trained checkpoint; this is learning versus no learning from matched initialization'])
(OUT/'result.json').write_text(json.dumps(result,indent=2))
l=series['Learning (original code)'][-1];f=series['Frozen initial policies'][-1]
html=f'''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>בקרת למידה — משחק חוזר</title><style>:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}}main{{max-width:850px;margin:auto;padding:18px}}section{{background:white;padding:20px;margin:16px 0;border-radius:12px}}h1{{font-size:28px}}h2{{font-size:22px}}img{{width:100%}}a{{color:#0755a0;overflow-wrap:anywhere}}.note{{background:#fff0c2}}</style><main><h1>מה משתנה כשמכבים את הלמידה?</h1><section class="note"><b>בקרה מזווגת: 32 שחקנים, 32 בוררי שותפים, 1,000 סבבים, זרע אחד.</b><p>שתי הריצות מתחילות מאותם משקלים ומאותה תצורה. באחת מתבצעים עדכוני הלמידה המקוריים; בשנייה הרשתות נשארות קפואות וכל יתר פעולות המשחק נמשכות.</p></section><section><h2>התוצאה הנמדדת</h2><p>במאה הסבבים האחרונים, שיעור הפעולות המשתפות הוא <b>{l['cooperation']:.1%} עם למידה</b>, לעומת <b>{f['cooperation']:.1%} ללא למידה</b>.</p><p>התשלום האישי הממוצע לפעולה באותו מקטע: <bdi dir="ltr">{l['mean_payoff_per_action']:.4f}</bdi> עם למידה, לעומת <bdi dir="ltr">{f['mean_payoff_per_action']:.4f}</bdi> ללא למידה. מדובר בממוצע מדווח על תשלומים אישיים; הסוכנים לא מקבלים תגמול קבוצתי.</p><img src="comparison.png" alt="השוואת למידה מול רשתות קפואות"><p><a href="comparison.png">הגרף בגודל מלא</a></p></section><section><h2>מה אומת?</h2><ul><li>הרצה חוזרת של הלמידה שיחזרה בדיוק את כל שורות התוצאות האישיות ואת מערכי המפגשים והבחירות שנשמרו בריצה הקודמת.</li><li>כל 64 טביעות האצבע של המשקלים ההתחלתיים זהות בין הלמידה לבקרה.</li><li>הפעולה הראשונה ובחירת השותף הראשונה של כל סוכן זהות.</li><li>כל הרשתות הלומדות השתנו; אף פרמטר ברשתות הקפואות לא השתנה.</li><li>כל שורת תגמולים תואמת לתשלומים האישיים של מטריצת המשחק.</li></ul></section><section><h2>גבולות המסקנה</h2><p>במשחק הזה, התשלום האישי הממוצע לפעולה בכלל האוכלוסייה שווה <bdi dir="ltr">−0.2 + 0.4 × p(C)</bdi>. לכן שיעור שיתוף הפעולה והתשלום הממוצע אינם שתי ראיות בלתי־תלויות. התפלגות התשלומים בין סוכנים נדרשת כדי לבדוק מי מרוויח ומי נושא בעלות.</p><p>ההשוואה מבודדת את הפעלת עדכוני הלמידה בריצה המסוימת הזאת. היא אינה מספקת הכללה לזרעים אחרים או לאימון מלא, ואינה מבודדת את השפעת למידת בחירת השותפים מזו של למידת הפעולות.</p><p>עדיין נשמרו הבעיות שזיהינו בקוד המקורי. הריצה סינכרונית במקום מבוזרת ב־Ray. אין כאן ראיה להעדפה אלטרואיסטית פנימית או מסקנה לגבי רובוטים בעולם האמיתי.</p><p>השלב הבא: השוואה מבוקרת למימוש עם תיקונים מסומנים, ולאחריה כמה זרעים ואימון ממושך. ה־goal נשאר פעיל.</p><p><a href="result.json">הנתונים והאימותים</a> · <a href="../graph_ipd_original_loop_paper_pilot_v1/index.html">הניסוי הקודם</a> · <a href="../graph_ipd_original_loop_paper_pilot_frozen_v1/provenance.json">תיעוד הבקרה</a></p></section></main></html>'''
(OUT/'index.html').write_text(html,encoding='utf-8');print(json.dumps(dict(learning_last=l,frozen_last=f,checks=result['checks'])))
