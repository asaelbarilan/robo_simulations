from pathlib import Path
import argparse,base64,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    refs=[]
    for path in sorted(root.glob('references_*.json')):
        data=json.loads(path.read_text())
        for label,runs in data.items():
            cfg=runs[0]['config']
            refs.append(dict(agents=cfg['agents'],ports=cfg['ports'],policy=label,
                team_return=float(np.mean([r['team_return'] for r in runs])),
                deliveries=float(np.mean([sum(r['deliveries']) for r in runs])),
                survivors=float(np.mean([sum(r['alive']) for r in runs]))))
    models=[json.loads(p.read_text()) for p in sorted(root.glob('charging_n*_seed*.json'))]
    learned=[]
    for m in models:
        for mode,runs in m['evaluations'].items():
            learned.append(dict(agents=m['config']['agents'],ports=m['config']['ports'],alpha=m['alpha'],seed=m['seed'],mode=mode,
                team_return=float(np.mean([r['team_return'] for r in runs])),
                deliveries=float(np.mean([sum(r['deliveries']) for r in runs])),survivors=float(np.mean([sum(r['alive']) for r in runs]))))
    audit=json.loads((root/'yield_audit.json').read_text());interventions=[]
    for ports in (1,6):
        rr=[r for r in audit['rows'] if r['ports']==ports]
        interventions.append(dict(ports=ports,pairs=len(rr),costly_help=sum(r['costly_help'] for r in rr),
            costly_team_gain=sum(r['costly_team_gain'] for r in rr),
            mutual_gain=sum(r['own_change']>1e-8 and r['others_change']>1e-8 for r in rr),
            others_changed=sum(abs(r['others_change'])>1e-8 for r in rr)))
    info_path=root/'information_audit.json'
    info=json.loads(info_path.read_text()) if info_path.exists() else None
    summary=dict(information_audit=info is not None,status='complete' if len(models)==36 else 'partial',models=len(models),planned=36,references=refs,per_seed=learned,interventions=interventions)
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    policies=['0.25','0.4','0.6','0.9','priority']
    for ax,n in zip(axes,(3,6)):
        for ports,offset,label in [(1,-.18,'Shared dock'),(n,.18,'Dedicated docks')]:
            rr=[next(r for r in refs if r['agents']==n and r['ports']==ports and r['policy']==policy) for policy in policies]
            ax.bar(np.arange(5)+offset,[r['team_return'] for r in rr],.36,label=label)
        ax.set_xticks(range(5),['25%','40%','60%','90%','Priority']);ax.set_ylabel('Team material return');ax.set_title(f'{n} drones: scripted controls');ax.legend()
    fig.tight_layout();fig.savefig(root/'references.png',dpi=170);plt.close(fig)
    if len(models)==36:
        fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
        for ax,(n,ports) in zip(axes.flat,[(3,1),(3,3),(6,1),(6,6)]):
            for i,alpha in enumerate((0,.5,1)):
                rr=[r['team_return'] for r in learned if r['agents']==n and r['ports']==ports and r['alpha']==alpha and r['mode']=='stochastic']
                ax.bar(i,np.mean(rr),color=['#3685b6','#de9d32','#6c9e65'][i]);ax.scatter([i]*3,rr,color='#203449',zorder=3)
            ref=next(r['team_return'] for r in refs if r['agents']==n and r['ports']==ports and r['policy']=='0.25')
            ax.axhline(ref,color='#777',linestyle='--',label='Scripted25% threshold')
            ax.set_xticks(range(3),['Individual','Social .5','Team']);ax.set_title(f'{n} drones / {ports} ports')
            ax.set_ylabel('Sampled-policy team material return');ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(root/'learned.png',dpi=170);plt.close(fig)
    pic=base64.b64encode((root/'references.png').read_bytes()).decode()
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>משלוחים ומשאב טעינה משותף</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;background:#f4f7fb;color:#17263b}section{background:white;padding:24px;border-radius:12px;margin:20px 0}img,video{width:100%}a{color:#145b9e}h1,h2{line-height:1.4}@media(prefers-color-scheme:dark){body{background:#101a2a;color:#edf5ff}section{background:#1c2b40}a{color:#9bd1ff}}</style><h1>משלוחים וטעינה משותפת בתלת־ממד</h1>',
        '<p>הרחפנים מבצעים משלוחים וחוזרים לאזור המתנה. טעינה תופסת עמדה מוגבלת; המתנה ונסיעה צורכות אנרגיה. ההחלטות הן לצאת למשלוח, לבקש טעינה או להמתין. מסלולי הטיסה ובקר הטיסה קבועים. המודל משתמש בסביבה המקורית, אך האנרגיה מופשטת ואין מודל התנגשויות.</p>',
        '<section><h2>מה בדיוק נבדק?</h2><p>בתרחיש המשותף יש עמדה אחת. בביקורת יש עמדה אישית קבועה לכל רחפן, כדי להסיר גם תחרות וגם שינוי מסלולים עקב הקצאת עמדה. ברירת המחדל כוללת נורות סוללה חלשה מקומיות ואידאליות; אין הודעות, אבל יש אותות ציבוריים. ערך המשימה וסוללה מדויקת של אחרים אינם בתצפית.</p><p>סדר הכניסה לעמדה המשותפת מוגרל בתחילת אפיזודה ונשאר קבוע בה. הוא עלול ליצור המתנה לא הוגנת; טרם בודדנו את השפעתו מול תור FIFO. לא מייחסים כל רעב למשאב להעדר אלטרואיזם.</p></section>',
        '<section><h2>בקרי ייחוס כתובים מראש</h2><p>ספים של 25%, 40%, 60% ו־90% קובעים מתי להפסיק לטעון. נוסף בקר עדיפות עם מידע גלובלי; הוא אינו אופטימום ואינו מקבל אותו מידע כמו סוכן מבוזר. הגרף הוא תוצאת תזמון, לא למידה של אלטרואיזם.</p><img alt="השוואת בקרי טעינה כתובים מראש" src="data:image/png;base64,'+pic+'"></section>',
        '<section><h2>האם בכלל יש מחיר אישי לעזרה?</h2><p>שינינו רק רחפן אחד: סף הטעינה שלו ירד מ־90% ל־25%, בעוד שאר הרחפנים נשארו עם סף 40% והגיבו כרגיל. נבדקו כל שש הזהויות ב־20 עולמות קבועים, תחת עמדה משותפת ועמדות אישיות. מחיר אישי הוא שינוי שלילי בתועלת החומרית של הרחפן; עזרה היא שינוי חיובי בתועלת האחרים. זו התערבות במדיניות כתובה מראש, לא ראיה לעזרה שנלמדה.</p>']
    for r in interventions:
        parts.append(f'<p><b>{"עמדה משותפת" if r["ports"]==1 else "עמדות אישיות"}:</b> מתוך {r["pairs"]} זוגות הרצות, נמצאו {r["costly_help"]} מקרי מחיר אישי עם תועלת לאחרים; ב־{r["costly_team_gain"]} מהם גם התועלת הכוללת עלתה. ב־{r["mutual_gain"]} מקרים גם הרחפן וגם האחרים הרוויחו. אלו מקרים תלויים באותם עולמות, לא ניסויים עצמאיים ולא שכיחות כללית בטבע.</p>')
    parts.append('</section><section><h2>מצב האימון</h2>')
    parts.append(f'<p>הושלמו {len(models)} מתוך 36 מודלים מתוכננים: שלושה ושישה רחפנים, שתי תשתיות טעינה, שלוש מטרות ושלושה זרעי אימון. כל אימון כולל 600 אפיזודות. המשקל החברתי קבוע; נלמדת מדיניות אפשרויות טבלאית עם Adam. תוצאות חלקיות אינן מסקנה השוואתית.</p>')
    if len(models)==36:
        for n in (3,6):
            for ports in (1,n):
                values=[]
                for alpha in (0,.5,1):
                    rr=[r for r in learned if r['agents']==n and r['ports']==ports and r['alpha']==alpha and r['mode']=='stochastic']
                    values.append(f'{np.mean([r["team_return"] for r in rr]):.1f}')
                parts.append(f'<p>{n} רחפנים, {ports} עמדות: תועלת בדגימת המדיניות {" / ".join(values)} בסדר אישי / חברתי / קבוצתי. יש להשוות גם לבקרים הפשוטים ולשונות בין האימונים בקובץ המספרי.</p>')
                for field,label in [('deliveries','מספר משלוחים'),('survivors','רחפנים פעילים בסיום')]:
                    vals=[np.mean([r[field] for r in learned if r['agents']==n and r['ports']==ports and r['alpha']==alpha and r['mode']=='stochastic']) for alpha in (0,.5,1)]
                    parts.append('<p>'+label+': '+' / '.join(f'{v:.2f}' for v in vals)+' באותו סדר. אלו ממוצעים, לא ספירה מהרצה יחידה.</p>')
    if len(models)==36:
        pic2=base64.b64encode((root/'learned.png').read_bytes()).decode()
        parts.append('<img alt="ביצועי מדיניות שנלמדו בשלושה זרעי אימון לעומת בקר סף" src="data:image/png;base64,'+pic2+'">')
        parts.append('<p>תוצאה נמוכה של מדיניות עם תגמול קבוצתי אינה אומרת שהמטרה הקבוצתית עצמה מעדיפה בזבוז. היא יכולה לנבוע מאימון, שיוך קרדיט ומידע חסר. אין כאן הוכחת התכנסות. בחינת מדיניות בקרה פשוטה היא חלק מהפרשנות, ולא רק ההשוואה בין שלוש מטרות.</p>')
    if info is not None:
        parts.append('<h2>הסרת נורות סוללה במדיניות קפואה</h2><p>נבדקו20 עולמות חדשים לכל מודל, עם ובלי נורת סוללה חלשה אצל שותפים. המיקום ונורת זמינות המטען נשארו. זו בדיקת שינוי מידע לאחר האימון, לא אימון מחדש ולא הוכחה שתקשורת הכרחית.</p>')
        for n in (3,6):
            for ports in (1,n):
                values=[]
                for alpha in (0,.5,1):
                    rr=[r['hidden_minus_visible'] for r in info['rows'] if r['agents']==n and r['ports']==ports and r['alpha']==alpha]
                    values.append(f'{np.mean(rr):+.2f}')
                parts.append(f'<p>{n} רחפנים, {ports} עמדות: שינוי התועלת לאחר הסרת הנורות '+ ' / '.join(values)+' בסדר אישי / חברתי / קבוצתי. סימן שלילי פירושו ירידה בתפוקה.</p>')
    parts.append('</section><section><h2>סרטון מהסביבה</h2>')
    for directory in sorted(root.glob('replay_*')):
        if (directory/'index.html').exists():parts.append(f'<p><a href="{directory.name}/index.html">{directory.name}</a></p>')
    parts.append('</section><section><h2>מחקר קרוב ומגבלות</h2><p>תיאום טעינה כבר נחקר. <a href="https://people.cs.nycu.edu.tw/~lhyen/files/papers/chi_short.pdf">Chen ו־Yen</a> בחנו שירות וטעינה מבוזרים עם תצפיות חלקיות. <a href="https://d2j16w31g89z0j.cloudfront.net/site/ictc2026/abs/C7-1.pdf#page=1">עבודה מ־2026 על הובלה וטעינה</a> קרובה במיוחד למשאב משותף ולמדיניות נלמדת; טקסט העמוד הראשון נבדק, לא אומת שחזור מלא. אין טענת מקוריות למשימה.</p><p>אין עדיין מנגנון ללמידת העדפות, תוצאות על מועדים אחרונים, אימון על אובדן סוכן או תפיסה מתמונה במשפחה הזו. מחיר אישי תלוי בהגדרת הקרדיט למשלוח. שלושה זרעי אימון הם פיילוט. <a href="summary.json">תוצאות מפורטות</a> · <a href="yield_audit.json">התערבויות</a> · <a href="../../docs/charging_protocol.md">פרוטוקול</a></p></section></html>')
    (root/'index.html').write_text('\n'.join(parts),encoding='utf8');print(json.dumps(summary['interventions']))


if __name__=='__main__':main()
