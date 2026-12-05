from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def check(r):
    c=r['config'];np.testing.assert_allclose(np.array(r['jobs'])*c['job_value']-np.array(r['cleans'])*c['clean_cost'],r['material'],atol=1e-7)
    np.testing.assert_allclose(sum(r['material']),r['team_return'],atol=1e-7)
    assert min(r['dirt'])>=-1e-8
    assert sum(r['removed'])<=sum(r['cleans'])*c['clean_rate']*c['clean_seconds']+1e-8

def main():
    out=ROOT/'examples/persistent_facility_v1';spec=json.loads((out/'protocol.json').read_text());rows=[];count=0
    for name,h in spec['source_hashes'].items():
        p=ROOT/'src/uavsim'/('core/'+name if name=='kinematics.py' else name);assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    for path in sorted(out.glob('*_seed*.json')):
        d=json.loads(path.read_text());assert d['protocol']==spec
        assert np.isfinite(np.load(path.with_suffix('.npy'))).all()
        for collection in (d['evaluation'],d['replacement'],d['long_evaluation']):
            for r in collection:check(r);count+=1
        for r in d['interventions']:
            check(r['baseline']);check(r['without_cleaning']);count+=2
            delta=np.array(r['baseline']['material'])-r['without_cleaning']['material'];i=r['actor']
            np.testing.assert_allclose(delta[i],r['own_change']);np.testing.assert_allclose(delta.sum()-delta[i],r['others_change'])
        rr=d['evaluation'];cleans=np.mean([r['cleans'] for r in rr],axis=0);total_clean=cleans.sum()
        rows.append(dict(model=path.name,n=d['config']['agents'],coupling=d['config']['coupling'],alpha=d['alpha'],gamma=d['gamma'],activity=d['show_activity'],seed=d['seed'],
            team_return=float(np.mean([r['team_return'] for r in rr])),jobs=float(np.mean([sum(r['jobs']) for r in rr])),cleans=float(total_clean),
            material_by_agent=np.mean([r['material'] for r in rr],axis=0).tolist(),clean_by_agent=cleans.tolist(),
            largest_clean_share=float(cleans.max()/total_clean) if total_clean else 0.,
            long_return_per_second=float(np.mean([r['team_return']/r['seconds'] for r in d['long_evaluation']])),
            replacement_return=float(np.mean([r['team_return'] for r in d['replacement']])),
            intervention_count=len(d['interventions']),costly_count=sum(r['costly_contribution'] for r in d['interventions']),
            mutual_count=sum(r['own_change']>1e-8 and r['others_change']>1e-8 for r in d['interventions']),
            mean_own_change=float(np.mean([r['own_change'] for r in d['interventions']])),mean_other_change=float(np.mean([r['others_change'] for r in d['interventions']]))))
    refs=[]
    for path in out.glob('references_*.json'):
        d=json.loads(path.read_text())
        for policy,rr in d.items():
            for r in rr:check(r);count+=1
            refs.append(dict(n=rr[0]['config']['agents'],coupling=rr[0]['config']['coupling'],policy=policy,team_return=float(np.mean([r['team_return'] for r in rr]))))
    summary=dict(status='complete' if len(rows)==48 else 'partial',models=len(rows),planned=48,accounting_records=count,per_seed=rows,references=refs)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    if len(rows)!=48:print(json.dumps(dict(models=len(rows),status='partial')));return
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,(n,coupling) in zip(axes.flat,[(n,c) for n in (3,6) for c in ('shared','private','clear')]):
        for i,alpha in enumerate((0,1)):
            rr=[r['team_return'] for r in rows if (r['n'],r['coupling'],r['alpha'],r['gamma'],r['activity'])==(n,coupling,alpha,.99,True)]
            assert len(rr)==3;ax.bar(i,np.mean(rr),color=['#2483b6','#bb794b'][i]);ax.scatter([i]*3,rr,color='black',zorder=3)
        for policy,color in [('threshold','#32764a'),('never_clean','#923a44')]:
            value=next(r['team_return'] for r in refs if (r['n'],r['coupling'],r['policy'])==(n,coupling,policy))
            ax.axhline(value,color=color,linestyle='--',label=policy)
        ax.set_xticks([0,1],['Own reward','Team reward']);ax.set_title(f'{n} robots / {coupling}');ax.set_ylabel('Team material return /480s');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    parts=['''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה בעולם מתמשך</title><style>body{font:19px/1.8 Arial;max-width:1100px;margin:auto;padding:22px;background:#f3f6fa;color:#17263b}section{background:white;padding:24px;border-radius:12px;margin:20px 0}a{color:#145b9e}img,video{width:100%}@media(prefers-color-scheme:dark){body{background:#101827;color:#edf4ff}section{background:#1c2b40}a{color:#9bd1ff}}</style><h1>עזרה נלמדת בעולם שממשיך להשתנות</h1><p>פיילוט של רובוטים ניידים המבצעים משלוחים ומתחזקים אזור העמסה משותף. המיקומים, ההתקדמות והחסימה נשמרים לאורך המשימה. אין איפוס בין הזדמנויות לעזור.</p><section><h2>מה השתנה מהניסוי הקודם?</h2><p>כל איסוף משלוח מגדיל חסימה. כשהיא מגיעה לסף, אי אפשר להוציא משלוחים נוספים. רובוט יכול לנסוע לנקודת שירות ולנקות; הוא משלם על הפעולה ומפסיד זמן עבודה. הניקוי משנה את העולם שממנו כולם ממשיכים לעבוד.</p><p>בכל אימון יש 30,000 צעדי עולם רצופים, עם מדיניות שנלמדת במהלך הפעולה. אין שותף שתוכנת להחזיר עזרה. בתנאי האישי כל סוכן מקבל רק תשלום על משלוחיו פחות עלות הניקוי שלו.</p><p>שלושה ושישה רובוטים; שלושה זרעי אימון לכל תנאי. זו משפחת משימות בהשראת Cleanup, לא רעיון משחק מקורי. מדובר ברובוטים קרקעיים עם תנועת תלת־ממד מקורית; פינוי מכני, התנגשויות וסוללה אינם מדומים. הנתיבים מופרדים מראש, והחסימה היא משתנה מופשט.</p></section><section><h2>תוצאות ובקרות</h2><p>נקודות הן שלושה אימונים נפרדים. קווים מקווקווים הם בקרים כתובים מראש: ללא ניקוי, ומתזמן ניקוי לפי סף עם מידע גלובלי. המתזמן אינו אופטימום או בסיס בעל אותו מידע. המדד הוא תועלת חומרית קבוצתית, לא התגמול החברתי שעבר לאימון.</p><img src="comparison.png" alt="השוואת תועלת אישית וקבוצתית בשלוש סביבות ובשני גדלי קבוצה">''']
    for n in (3,6):
        for coupling in ('shared','private','clear'):
            parts.append(f'<h3>{n} רובוטים — '+{'shared':'תשתית משותפת','private':'תשתית אישית','clear':'תשתית שאינה נחסמת'}[coupling]+'</h3>')
            for alpha in (0,1):
                rr=[r for r in rows if (r['n'],r['coupling'],r['alpha'],r['gamma'],r['activity'])==(n,coupling,alpha,.99,True)]
                parts.append('<p>'+('תגמול אישי' if alpha==0 else 'תגמול קבוצתי')+': תועלת בשלושת האימונים '+', '.join(f'{r["team_return"]:.1f}' for r in rr)+'. מספר פעולות ניקוי ממוצע: '+f'{np.mean([r["cleans"] for r in rr]):.1f}'+'.</p>')
    parts.append('</section><section><h2>בדיקת המשך על עומס והעדפה חברתית</h2><p>בגלל ההבדל בין שלושה לשישה רובוטים, נבדקו גם קצב ניקוי כפול ומשקל חברתי0.5 בזרעים חדשים. <a href="../persistent_capacity_v1/index.html">כל18 האימונים, התוצאות והסרטונים של ניסוי ההמשך</a>. זו חקירה בעקבות הממצא, לא בדיקה מאשרת של השערה שנקבעה לפניו.</p></section><section><h2>מה המחיר למסייע?</h2><p>לכל סוכן בנפרד החלפנו רק את בקשות הניקוי שלו בבקשת עבודה, והשארנו את האחרים מגיבים כרגיל. השווינו תועלת על פני כל המשימה. מחיר אישי אמיתי מחייב הפסד כולל למסייע ורווח לאחרים ביחס לחלופה הזאת, לא רק עלות מיידית.</p>')
    for n in (3,6):
        for alpha in (0,1):
            rr=[r for r in rows if (r['n'],r['coupling'],r['alpha'],r['gamma'],r['activity'])==(n,'shared',alpha,.99,True)]
            parts.append(f'<p>{n} רובוטים, '+('תגמול אישי' if alpha==0 else 'תגמול קבוצתי')+': '+str(sum(r['costly_count'] for r in rr))+' מקרים של מחיר אישי עם רווח לאחרים, מתוך '+str(sum(r['intervention_count'] for r in rr))+' התערבויות; '+str(sum(r['mutual_count'] for r in rr))+' מקרים של רווח לשני הצדדים. אלה מקרים תלויים באותם אימונים ועולמות, לא שיעור כללי בטבע.</p>')
    parts.append('</section><section><h2>אופק זמן, מידע ושותפים</h2>')
    for n in (3,6):
        for gamma,activity,label in [(.99,True,'אישי, אופק ארוך'),(.8,True,'אישי, היוון קצר'),(.99,False,'אישי, בלי נורת פעילות')]:
            rr=[r for r in rows if (r['n'],r['coupling'],r['alpha'],r['gamma'],r['activity'])==(n,'shared',0,gamma,activity)]
            parts.append(f'<p>{n} רובוטים, {label}: תועלת '+f'{np.mean([r["team_return"] for r in rr]):.1f}'+', וב־1,920 שניות קצב תועלת '+f'{np.mean([r["long_return_per_second"] for r in rr]):.3f}'+ ' לשנייה. בהחלפת סוכן 0 בסוכן שתמיד מבקש עבודה: '+f'{np.mean([r["replacement_return"] for r in rr]):.1f}'+' ב־480 שניות.</p>')
    parts.append('''<p>היוון קצר מקטין גם קרדיט על זמן נסיעה למשלוח, ולכן אינו מבודד לבדו את החשיבות של עזרה עתידית. החלפת שותף היא בדיקת מדיניות קפואה, לא למידה מחדש או הכללה לכל שותף.</p></section><section><h2>הפרשנות המדעית</h2><p>עזרה שמחזירה למסייע תועלת לאורך הזמן יכולה להילמד מתוך אינטרס אישי. היא אינה מחייבת העדפה אלטרואיסטית. אם הסרת הניקוי פוגעת גם בו וגם באחרים, מדובר בתרומה מועילה לכולם ביחס לחלופה שנבדקה.</p><p>תגמול קבוצתי שמניב פחות אינו מוכיח שהמטרה הקבוצתית רעה: למידה עצמאית עם תגמול משותף יכולה להתקשות בשיוך קרדיט. אין כאן הוכחת התכנסות. בקר ייחוס טוב יותר ממחיש פער אופטימיזציה. אין להסיק על מוסר, AGI או מקוריות ממשימה זו.</p><p>הניסוי מבחין בין עולם שמספק סיבה אישית לתחזק משאב לבין עולם שבו העזרה אינה נחוצה. הוא אינו פותר את השאלה מתי תילמד הקרבה נטולת החזר.</p><a href="summary.json">תוצאות מפורטות</a> · <a href="../../docs/persistent_facility_protocol.md">פרוטוקול והנחות</a></section><section><h2>סרטונים מהסביבה המקורית</h2>''')
    for r in sorted(out.glob('replay*/index.html')):parts.append(f'<p><a href="{r.parent.name}/index.html">{r.parent.name}</a></p>')
    parts.append('''</section><section><h2>מחקר קרוב</h2><p><a href="https://arxiv.org/html/2006.06051v1">LIO ו־Cleanup</a> בוחנים תמריצים נלמדים וחלוקת עבודה; אין כאן שחזור שלהם. <a href="https://arxiv.org/html/2610.13710v1">OpenSocialJax, אוקטובר 2026</a> בוחן הסתגלות של מודלי שפה למשחקים מתמשכים ומדווח על ריכוז נטל הניקוי. זו הסתגלות מודלים מאומנים, לא אותו סוג RL שבדקנו.</p></section></html>''')
    (out/'index.html').write_text('\n'.join(parts),encoding='utf8');print(json.dumps(dict(models=len(rows),accounting_records=count)))

if __name__=='__main__':main()
