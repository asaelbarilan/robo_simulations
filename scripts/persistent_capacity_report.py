from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from uavsim import persistent_facility
from uavsim.persistent_facility import Config,rollout
from persistent_facility_report import check
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'examples/persistent_capacity_v1';files=sorted(p for p in out.glob('*_seed*.json') if not p.stem.endswith('_interventions'));assert len(files)==18
    rows=[];count=0
    for path in files:
        d=json.loads(path.read_text());cfg=Config(**d['config']);q=np.load(path.with_suffix('.npy'))
        assert hashlib.sha256(Path(persistent_facility.__file__).read_bytes()).hexdigest()==d['protocol']['source_hash']
        assert np.isfinite(q).all()
        for r in d['evaluation']:check(r);count+=1
        diagnostic=out/(path.stem+'_interventions.json')
        if diagnostic.exists():ir=json.loads(diagnostic.read_text())
        else:
            ir=[]
            for seed in range(2000000,2000006):
                base=rollout(cfg,q,seed,480)
                for i in range(6):
                    alt=rollout(cfg,q,seed,480,override=(i,'skip_clean'));delta=base.total-alt.total
                    ir.append(dict(seed=seed,actor=i,baseline=base.metrics(),without_cleaning=alt.metrics(),own_change=float(delta[i]),others_change=float(delta.sum()-delta[i])))
            diagnostic.write_text(json.dumps(ir,indent=2),encoding='utf8')
        for r in ir:
            check(r['baseline']);check(r['without_cleaning']);count+=2
            delta=np.array(r['baseline']['material'])-r['without_cleaning']['material'];np.testing.assert_allclose(delta[r['actor']],r['own_change']);np.testing.assert_allclose(delta.sum()-delta[r['actor']],r['others_change'])
        rows.append(dict(model=path.name,rate=cfg.clean_rate,alpha=d['alpha'],seed=d['seed'],team_return=float(np.mean([r['team_return'] for r in d['evaluation']])),
            jobs=float(np.mean([sum(r['jobs']) for r in d['evaluation']])),cleans=float(np.mean([sum(r['cleans']) for r in d['evaluation']])),
            material_by_agent=np.mean([r['material'] for r in d['evaluation']],axis=0).tolist(),
            costly_count=sum(r['own_change']<0 and r['others_change']>0 for r in ir),mutual_count=sum(r['own_change']>0 and r['others_change']>0 for r in ir),interventions=len(ir)))
    refs=[]
    for file in out.glob('references_*.json'):
        for policy,rr in json.loads(file.read_text()).items():
            for r in rr:check(r);count+=1
            refs.append(dict(rate=rr[0]['config']['clean_rate'],policy=policy,team_return=float(np.mean([r['team_return'] for r in rr]))))
    summary=dict(models=18,accounting_records=count,per_seed=rows,references=refs,intervention_seeds=list(range(2000000,2000006)),status='complete')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    for ax,rate in zip(axes,(.75,1.5)):
        for i,alpha in enumerate((0,.5,1)):
            rr=[r['team_return'] for r in rows if r['rate']==rate and r['alpha']==alpha]
            ax.bar(i,np.mean(rr));ax.scatter([i]*3,rr,color='black',zorder=3)
        ax.axhline(next(r['team_return'] for r in refs if r['rate']==rate and r['policy']=='threshold'),linestyle='--',color='green',label='Scripted scheduler')
        ax.set_xticks(range(3),['Personal','Social .5','Team']);ax.set_title(f'6 robots / cleaning rate {rate}');ax.set_ylabel('Team material return /480s');ax.legend()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    parts=['''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עומס והעדפה חברתית</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:22px;background:#f3f6fa;color:#17263b}section{background:white;padding:24px;border-radius:12px;margin:20px 0}img{width:100%}a{color:#145b9e}@media(prefers-color-scheme:dark){body{background:#101827;color:#eef4ff}section{background:#1c2b40}a{color:#9bd1ff}}</style><h1>מתי התחשבות באחרים משנה את התוצאה?</h1><p>ניסוי המשך חוקר, לאחר שבפיילוט הראשוני שלושה רובוטים למדו לתחזק תשתית מתוך תגמול אישי ושישה נתקעו. מספר המשתמשים גדל, אך התשתית נשארה קבועה; לכן אי אפשר לייחס את ההבדל לגודל הקבוצה בלבד.</p><section><h2>מה נבדק</h2><p>שישה רובוטים, שתי מהירויות ניקוי, ושלוש מטרות: אישית, משקל חברתי 0.5, וקבוצתית. כל18 האימונים בוצעו בזרעים חדשים ובאותו תקציב30,000 צעדי עולם רציפים. עולמות הערכה חדשים. המשקל החברתי הוגדר מראש — לא נלמד.</p><p>הכפלת קצב הניקוי משנה את תפוקת התחזוקה, ולא את כל מרכיבי קיבולת המערכת. זו בדיקה חקרנית שנבחרה בעקבות הפיילוט, לא מחקר מאשר בלתי תלוי או חיפוש משקל מיטבי.</p><img src="comparison.png" alt="השפעת משקל חברתי וקצב ניקוי, כל שלושת זרעי האימון"></section><section><h2>כל התוצאות</h2>''']
    for rate in (.75,1.5):
        for alpha in (0,.5,1):
            rr=[r for r in rows if r['rate']==rate and r['alpha']==alpha]
            parts.append(f'<p>קצב {rate}, משקל {alpha}: תועלת קבוצתית '+', '.join(f'{r["team_return"]:.1f}' for r in rr)+'. מקרים של תרומה עם מחיר אישי לאורך המשימה: '+str(sum(r['costly_count'] for r in rr))+' מתוך108 התערבויות תלויות; רווח לשני הצדדים: '+str(sum(r['mutual_count'] for r in rr))+'.</p>')
    parts.append('''</section><section><h2>המשמעות והגבולות</h2><p>בתשתית המקורית, המשקל החברתי 0.5 שיפר את התועלת לעומת התגמול האישי בשלושת האימונים. זהו אפקט שימושי לבדיקה נוספת, אך אינו מראה שהמשקל עצמו נוצר בלמידה.</p><p>בתשתית המהירה, אחד משלושת הלומדים האישיים הגיע לביצועים גבוהים, והשניים האחרים נתקעו. לכן אין הוכחה שהעדפה חברתית הכרחית, ואין לייחס כל תקיעה לחוסר נכונות לעזור. יש כאן גם שונות בלמידה.</p><p>כדי למדוד מחיר אישי החלפנו, לכל סוכן בנפרד, רק את בקשות הניקוי שלו בעבודה; שאר המדיניות והשותפים המשיכו להגיב. מחיר נמדד על כל המשימה, לא רק ברגע הניקוי. זו חלופה אחת ולא פתרון תגובה מיטבית. מקרה יקר אינו מוכיח מניע מוסרי.</p><p>בקר התזמון הפשוט מהווה ייחוס ישים עם מידע גלובלי. פער אליו מזכיר שהמאמן המבוזר עדיין מוגבל. אין מקוריות מאומתת, פיזיקה של טיפול בפסולת או ניסוי ברובוטים פיזיים.</p></section><section><h2>סרטונים ותוצאות</h2>''')
    for file in sorted(out.glob('replay*/index.html')):parts.append(f'<p><a href="{file.parent.name}/index.html">{file.parent.name}</a></p>')
    parts.append('<p><a href="summary.json">כל המספרים</a> · <a href="../persistent_facility_v1/index.html">הפיילוט המתמשך והבקרות</a></p></section></html>')
    (out/'index.html').write_text('\n'.join(parts),encoding='utf8');print(json.dumps(dict(models=18,records=count)))

if __name__=='__main__':main()
