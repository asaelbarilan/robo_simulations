"""Compare all prespecified frozen information-control worlds, never partial runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from graph_ipd_evaluation_metrics import world_metrics
ROOT=Path(__file__).resolve().parents[1]/'examples'
OUT=ROOT/'graph_ipd_information_control5000_v1'
SEEDS=list(range(10000,10008));result={}
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,condition in zip(axes,['original','corrected']):
    modes={};hashes={}
    for mode in ['self','random','shuffled']:
        src=ROOT/f'graph_ipd_eval5000_{condition}_{mode}_v1'
        protocol=json.loads((src/'protocol.json').read_text())
        audit=json.loads((src/'result.json').read_text())
        assert protocol['mode']==mode and protocol['steps']==1000 and protocol['seeds']==SEEDS
        assert not protocol['learning'] and not audit['plumbing_only']
        assert [w['seed'] for w in audit['worlds']]==SEEDS
        assert all(w['policy_unchanged'] and len(w['actors'])==64 for w in audit['worlds'])
        hashes[mode]=[[a['policy_sha256'] for a in w['actors']] for w in audit['worlds']]
        modes[mode]=[world_metrics(src/f'world{s}',1000) for s in SEEDS]
        if mode=='shuffled':
            for seed in SEEDS:
                rows=json.loads((src/f'world{seed}/information_audit.json').read_text())
                assert len(rows)==32 and all(r['calls']==1000 and r['candidate_rows']==31000 for r in rows)
    assert hashes['self']==hashes['random']==hashes['shuffled']
    coop={m:np.array([w['cooperative_fraction'] for w in worlds]) for m,worlds in modes.items()}
    summary={m:float(v.mean()) for m,v in coop.items()}
    delta=coop['shuffled']-coop['random']
    result[condition]=dict(cooperation_means=summary,shuffled_minus_random_by_world=delta.tolist(),worlds=modes)
    ax.boxplot(list(coop.values()),labels=['Accurate','Random','Shuffled'])
    for x,values in enumerate(coop.values(),1):ax.scatter([x]*len(values),values,s=15)
    ax.set(title=condition,ylim=(0,1),ylabel='Cooperative action fraction')
OUT.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150)
(OUT/'result.json').write_text(json.dumps(dict(status='Completed 16 new evaluation worlds; no new training seeds',conditions=result,interpretation='Uniform shuffling yields uniform marginal partner choice for the original permutation-equivariant selector. This is a consistency control, not independent emergence evidence. True player history remains visible.'),indent=2))
sections=''
for condition,data in result.items():
    s=data['cooperation_means'];name='המקור' if condition=='original' else 'שני התיקונים'
    sections+=f'<section><h2>{name}</h2><p>בחירה נלמדת עם שיוך מידע נכון: <b>{s["self"]:.1%}</b> פעולות משתפות.</p><p>בחירה אקראית: <b>{s["random"]:.1%}</b>. בחירה נלמדת עם היסטוריות מעורבבות: <b>{s["shuffled"]:.1%}</b>.</p></section>'
(OUT/'index.html').write_text('''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>בקרת המידע בבחירת שותפים</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#172536;font:18px/1.8 Arial}main{max-width:850px;margin:auto;padding:18px}section{background:white;padding:20px;margin:16px 0;border-radius:12px}h1{font-size:28px}h2{font-size:22px}img{width:100%}a{color:#0755a0;overflow-wrap:anywhere}</style><main><h1>האם הבורר צריך לדעת למי שייכת ההיסטוריה?</h1><section><p>כל המודלים קפואים מסבב 5,000, זרע אימון אחד לכל מסלול. בכל תנאי שמונה עולמות הערכה של 1,000 סבבים. כל 64 טביעות האצבע של המדיניות תואמות, לא בוצעה למידה, וכל התשלומים האישיים נבדקו.</p></section>'''+sections+'''<section><img src="comparison.png" alt="השוואת שיעור שיתוף הפעולה בשלושה תנאי מידע"><a href="comparison.png">הגרף בגודל מלא</a></section><section><h2>איך לפרש את הבקרה?</h2><p>היסטוריות המועמדים עורבבו מחדש בכל בחירה. ההיסטוריות עצמן, קבוצת המועמדים והתגמולים נשמרו. השחקנים עדיין ראו את היסטוריית היריב האמיתית בעת בחירת הפעולה.</p><p>ממבנה הבורר המקורי נובע שבממוצע על ערבוב אחיד, לכל מועמד יש הסתברות בחירה אחידה. לכן הציפייה לדמיון לבחירה אקראית נגזרת מתמטית; אין כאן גילוי עצמאי נוסף של אלטרואיזם. מימושים סופיים של מסלולים אקראיים אינם חייבים לתת אותם מספרים בדיוק.</p><p>זו אינה למידה עם חישה מקומית, ואינה מוכיחה מה יקרה כאשר מאמנים מחדש בלי מידע גלובלי. התוצאה מוגבלת לאוכלוסיות שנבדקו.</p><p><a href="result.json">התוצאות האישיות בכל עולם</a> · <a href="../../docs/graph_ipd_information_control_protocol.json">הפרוטוקול והניבוי המתמטי</a> · <a href="../graph_ipd_robotics_gap_v1/index.html">הפערים בהעברה לרובוטים</a></p></section></main></html>''',encoding='utf-8')
print(json.dumps({c:v['cooperation_means'] for c,v in result.items()}))
