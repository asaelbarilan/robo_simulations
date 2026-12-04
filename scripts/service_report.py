"""Aggregate training replications, retaining raw runs and causal limitations."""
from pathlib import Path
import argparse,base64,html,json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from uavsim.service_game import ServiceConfig,ServiceWorld,rollout
from uavsim.service_reference import execute as optimal_reference

LABELS={'public':'שירות לאחרים','private':'שירות לעצמי','neighbor':'שירות לשכן','unnecessary':'שירות מיותר'}


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();root=a.directory
    records=[json.loads(f.read_text(encoding='utf8')) for f in sorted(root.glob('*_seed*.json'))]
    groups=defaultdict(list)
    for r in records: groups[(r['config']['task'],r['config']['agents'],r['alpha'])].append(r)
    rows=[]
    exact={}
    for (task,n,alpha),rs in sorted(groups.items()):
        if (task,n) not in exact:exact[task,n]=optimal_reference(ServiceConfig(**rs[0]['config']))
        means=[np.mean([v['team_return'] for v in r['evaluation']]) for r in rs]
        disabled=[np.mean([v['team_return'] for v in r['service_disabled']]) for r in rs]
        rows.append(dict(task=task,agents=n,alpha=alpha,training_replications=len(rs),
            mean=float(np.mean(means)),min=float(np.min(means)),max=float(np.max(means)),
            training_seed_means=means,service_disabled_mean=float(np.mean(disabled)),
            services=float(np.mean([v['services'] for r in rs for v in r['evaluation']])),
            reference=rs[0]['scripted_feasible_reference']['team_return'],optimal_reference=exact[task,n]['optimal_macro_return']))
    (root/'exact_references.json').write_text(json.dumps({f'{t}_n{n}':v for (t,n),v in exact.items()},indent=2),encoding='utf8')
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    colors=['#3477bc','#ec9f24','#299e75']
    for ax,task in zip(axes.flat,LABELS):
        for alpha,color in zip([0,.5,1],colors):
            rr=[r for r in rows if r['task']==task and r['alpha']==alpha]
            if not rr:continue
            ax.errorbar([r['agents'] for r in rr],[r['mean'] for r in rr],
                yerr=[[r['mean']-r['min'] for r in rr],[r['max']-r['mean'] for r in rr]],
                marker='o',capsize=4,color=color,label=f'alpha={alpha:g}')
        ax.set_title(task);ax.set_xlabel('Drones (separate training)');ax.set_ylabel('Material team return')
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Native 3D service pilot | bars: min/max of training-seed means (not confidence intervals)')
    fig.tight_layout();fig.savefig(root/'results.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,task in zip(axes.flat,LABELS):
        for alpha,color in zip([0,.5,1],colors):
            rs=groups.get((task,6,alpha),[])
            if not rs:continue
            curves=np.array([r['curve'] for r in rs]);average=curves.mean(axis=0)
            ax.plot(np.arange(24,len(average)),np.convolve(average,np.ones(25)/25,'valid'),color=color,label=f'alpha={alpha:g}')
        ax.set_title(task+' | n=6');ax.set_xlabel('Training episodes');ax.set_ylabel('Exploratory team return')
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(root/'learning.png',dpi=160);plt.close(fig)
    # Two counterfactuals: policy response allowed versus other actions held fixed.
    cf_rows=[]
    for r in records:
        cfg=ServiceConfig(**r['config']);q=np.load(root/(r['key']+'.npy'))
        base,_=rollout(cfg,q,910000)
        for i in range(cfg.agents):
            cf=ServiceWorld(cfg,910000)
            for step in base.history:
                act=np.array(step['actions']);act[i]=0;cf.step(act)
            delta=base.total-cf.total
            cf_rows.append(dict(model=r['key'],agent=i,actual_services=int(base.services[i]),
                fixed_other_actions=dict(own=float(delta[i]),others=float(delta.sum()-delta[i])),
                responding_other_policies=r['interventions'][i]))
    (root/'counterfactual_audit.json').write_text(json.dumps(cf_rows,indent=2),encoding='utf8')
    summary=dict(status='complete' if len(records)==108 else 'partial',models=len(records),
        rows=rows,interpretation='Three training replications; evaluation seeds vary starts/ties, not task family. No significance or novelty claim.')
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    def embed(name):return 'data:image/png;base64,'+base64.b64encode((root/name).read_bytes()).decode()
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>פיילוט למידה בתלת־ממד</title>',
        '<style>body{font:19px/1.8 Arial;max-width:1100px;margin:auto;padding:20px;background:#f4f7fb;color:#13243a}section{background:white;border:1px solid #ccd6e3;border-radius:12px;padding:22px;margin:20px 0}img,video{width:100%}a{color:#135fa5}h1,h2{line-height:1.4}.number{direction:ltr;display:inline-block} @media(prefers-color-scheme:dark){body{background:#101826;color:#eef5ff}section{background:#182538;border-color:#4c607a}a{color:#8ecaff}}</style>',
        '<h1>למידת שירות במשימת נחיל תלת־ממדית</h1>',
        f'<p>מצב: {summary["status"]}; הושלמו {len(records)} מתוך 108 אימונים מתוכננים. משפחת משימות אחת עם ארבעה תנאי תלות, לא ארבעה יישומים פיזיים שונים.</p>',
        '<section><h2>מה נלמד?</h2><p>Q-learning טבלאי עצמאי בוחר בין בדיקה לשירות. בקר הטיסה והנתיבים קבועים. המשקלים החברתיים אינם נלמדים. תלת־הממד משתמש בקינמטיקה ובמצלמה של הסביבה הקיימת; חוק השירות מופשט. אין הודעות בין סוכנים, אך יש נורות מצב אידאליות גלויות לכל, ואימון חברתי מקבל תגמולי אחרים.</p>',
        '<p>תוצאה קבוצתית = 4 × בדיקות מוצלחות פחות 0.8 × פעולות שירות. תרשים מציג ממוצע על זרעי אימון; פסי הטווח הם מינימום ומקסימום בין שלושת האימונים, ולא רווחי סמך. זרעי ההערכה אינם 20 אימונים עצמאיים.</p></section>',
        '<img alt="תוצאות לפי תנאי וגודל קבוצה" src="'+embed('results.png')+'">']
    for task in LABELS:
        parts.append('<section><h2>'+LABELS[task]+'</h2>')
        for n in [3,6,10]:
            rr=[r for r in rows if r['task']==task and r['agents']==n]
            if not rr:continue
            parts.append(f'<h3>{n} רחפנים</h3>')
            for r in rr:
                name={0:'אישי',.5:'חברתי, משקל 0.5',1:'קבוצתי'}[r['alpha']]
                parts.append(f'<p><b>{name}:</b> תוצאה {r["mean"]:.1f}; טווח בין אימונים {r["min"]:.1f}–{r["max"]:.1f}; ממוצע שירותים {r["services"]:.1f}; כשהשירות מושבת: {r["service_disabled_mean"]:.1f}.</p>')
            parts.append(f'<p>לוח שירות ישים שנכתב מראש: {rr[0]["reference"]:.1f}. ייחוס מרכזי אופטימלי למשחק ההחלטות הסופי: {rr[0]["optimal_reference"]:.1f}; נבדק גם בגלגול הדינמיקה התלת־ממדית. אינו אלגוריתם מבוזר.</p>')
        parts.append('</section>')
    parts.append('<h2>מהלך האימון — שישה רחפנים</h2><img alt="עקומות אימון" src="'+embed('learning.png')+'">')
    parts.append('<section><h2>סרטונים מהמדיניות שנלמדה</h2><p>הסרטונים נבחרים לפי זרע אימון 71 וזרע הערכה 910000 שהוגדרו מראש, ללא חיפוש ההרצה המוצלחת ביותר.</p>')
    for directory in sorted(root.glob('replay_*')):
        if (directory/'index.html').exists():parts.append(f'<p><a href="{directory.name}/index.html">{html.escape(directory.name)}</a></p>')
    parts.append('</section><section><h2>מה אי אפשר להסיק</h2><p>עזרה תחת תגמול אישי עשויה לנבוע מהחזר עתידי ומהתגובה של השותפים. יתרון של תגמול חברתי אינו מוכיח שהמשקל נלמד, שהעזרה יקרה למסייע לאורך כל המשימה, או שזה פתרון חדש. שמרנו התערבויות עם תגובת שותפים ועם פעולות שותפים קבועות כדי להבחין בין ההסברים. אין בדיקה של תפיסה, אווירודינמיקה, בטיחות אדם, כדורגל או הכללה ל־100 רובוטים.</p><p><a href="summary.json">סיכום מספרי</a> · <a href="counterfactual_audit.json">בדיקות התערבות</a> · <a href="../../docs/service_pilot_protocol.md">פרוטוקול</a></p></section></html>')
    (root/'index.html').write_text('\n'.join(parts),encoding='utf8')
    print(json.dumps(dict(models=len(records),rows=len(rows))))

if __name__=='__main__':main()
