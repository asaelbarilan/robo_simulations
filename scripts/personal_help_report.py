from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from uavsim.personal_help import Config,payoff

ROOT=Path(__file__).resolve().parents[1]
def main():
    groups=[];count=0
    for directory in ('personal_help_v1','personal_help_continuing_v1'):
        root=ROOT/'examples'/directory
        for path in sorted(root.glob('*_seed*.json')):
            d=json.loads(path.read_text());cfg=Config(**d['config']);q=np.load(path.with_suffix('.npy'));assert np.isfinite(q).all()
            hashes=d['protocol'].get('source_hashes',{'personal_help.py':d['protocol'].get('source_sha256')})
            for name,digest in hashes.items():assert hashlib.sha256((ROOT/'src/uavsim'/name).read_bytes()).hexdigest()==digest
            for collection in [d['evaluation']]+list(d['cross_partner'].values()):
                for r in collection:
                    rewards=np.array([payoff(cfg,i,a) for i,a in zip(r['actors'],r['actions'])])
                    np.testing.assert_allclose(rewards,r['rewards']);np.testing.assert_allclose(rewards.sum(axis=0),r['personal']);count+=1
            rows=d['evaluation'];acts=[a for r in rows for a in r['actions']];learner=[a for r in rows for i,a in zip(r['actors'],r['actions']) if i==0]
            mean_own=np.mean([r['own_change'] for r in d['intervention']]);mean_other=np.mean([r['others_change'] for r in d['intervention']])
            groups.append(dict(file=path.name,directory=directory,task=cfg.task,condition='continuing' if 'continuing' in directory else cfg.condition,memory=cfg.memory,
                partner=d['partner'] or 'selfplay',episodes=d['episodes'],seed=d['training_seed'],help_rate=float(np.mean(acts)),learner_help_rate=float(np.mean(learner)),
                per_agent_return_per_opportunity=float(sum(sum(r['personal']) for r in rows)/(2*len(acts))),own_change=float(mean_own),other_change=float(mean_other),
                intervention_scope='First actor, which may be scripted in reciprocal-partner condition',
                learner_intervention_own_change=float(np.mean([r['own_change'] for r in d['intervention'] if r['actor']==0])),
                learner_intervention_other_change=float(np.mean([r['others_change'] for r in d['intervention'] if r['actor']==0])),
                cross_partner={key:dict(learner_help_rate=float(np.mean([a for r in rr for i,a in zip(r['actors'],r['actions']) if i==0])),learner_return=float(np.mean([r['personal'][0] for r in rr]))) for key,rr in d['cross_partner'].items()}))
    out=ROOT/'examples/personal_help_summary';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(dict(models=len(groups),accounting_records=count,per_seed=groups),indent=2),encoding='utf8')
    labels=[('single',True,'selfplay',28800),('repeated',True,'selfplay',2400),('continuing',True,'selfplay',2400),('continuing',True,'selfplay',12000),('continuing',False,'selfplay',12000),('continuing',True,'reciprocal',12000)]
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,task in zip(axs,('passage','mapping')):
        for x,(c,m,p,e) in enumerate(labels):
            rr=[r['learner_help_rate'] for r in groups if (r['task'],r['condition'],r['memory'],r['partner'],r['episodes'])==(task,c,m,p,e)]
            assert len(rr)==3
            ax.bar(x,np.mean(rr)*100);ax.scatter([x]*3,np.array(rr)*100,color='black',zorder=3)
        ax.set_xticks(range(6),['Single\n28,800 ep','Known end\n2,400 ep','Unknown end\n2,400 ep','Unknown end\n12,000 ep','No memory\n12,000 ep','Scripted peer\n12,000 ep']);ax.tick_params(axis='x',labelsize=8);ax.set_ylim(0,105);ax.set_title(task);ax.set_ylabel('Learner 0 helping opportunities (%)')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    html=['''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>עזרה ללא תגמול חברתי</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:22px;background:#f3f6fa;color:#17263b}section{padding:22px;background:white;border-radius:12px;margin:20px 0}img,video{width:100%}a{color:#145b9e}@media(prefers-color-scheme:dark){body{background:#101827;color:#edf5ff}section{background:#1d2b40}a{color:#9bd1ff}}</style><h1>האם עזרה נלמדת מתוך תגמול אישי בלבד?</h1><p>פיילוט מנגנון מ־5 בדצמבר 2026. בכל האימונים הסוכן מקבל רק את התועלת שלו. אין בונוס על עזרה, משקל חברתי או בחירת מודל לפי הצלחת הקבוצה.</p><section><h2>מה בנינו ומה עדיין לא</h2><p>שתי סצנות בהשראת משימות: ויתור על חלון מעבר לטובת משלוח של אחר, והחזקת נקודת ייחוס ידועה לטובת מיפוי של אחר. הן חולקות משחק עזרה בתורות. אלו אינן שתי הוכחות עצמאיות בעולם האמיתי.</p><p>מסלולי האפשרויות חושבו בדינמיקת התלת־ממד המקורית. כל מפגש מתחיל מעמדות חדשות. תועלת המשלוח ואיכות המיפוי הן כללים מופשטים: אין פתרון ניווט במעבר, מודל התנגשויות, SLAM או תפיסה ממצלמה. המידע על פעולת השותף אידאלי; ללא הודעות אין פירושו ללא מידע חברתי.</p></section><section><h2>ההשוואה</h2><p>סוכן יכול להשלים עבודה משלו בשווי 1 או לעזור בעלות 0.2. עזרה עולה לו 1.2 ביחס לחלופה המיידית. המקבל מרוויח 4 במקום 0 בתרחיש המעבר, או במקום 1 במיפוי. תורות התפקידים מתחלפים.</p><p>השווינו מפגש יחיד, 12 מפגשים שסופם ידוע, והמשך שאינו ידוע לסוכן: אחרי כל מפגש הסתברות סיום 10%. תקרה חישובית נסתרת של 120 מפגשים. נוסף תנאי שבו העזרה אינה נחוצה, הסרת זיכרון, ואימון מול שותף הדדי כתוב מראש.</p><p>במשחק הסופי הידוע, הבחירה האישית בתור האחרון היא לא לעזור; אינדוקציה לאחור מאפשרת לפרק את ההדדיות. לכן הכישלון בתנאי הזה אינו רק בעיית אופטימיזציה. בתנאי ההמשך הלא־ידוע יש אפשרות להחזר עתידי, אך לא הבטחה שהלמידה תגלה אותו.</p><img src="comparison.png" alt="שיעור עזרה של הלומד בלבד, שלושה זרעי אימון לכל תנאי"></section><section><h2>תוצאות לפי תנאי</h2>''']
    for task in ('passage','mapping'):
        html.append('<h3>'+('ויתור על מעבר' if task=='passage' else 'סיוע למיפוי')+'</h3>')
        for c,m,p,e in labels:
            rr=[r for r in groups if (r['task'],r['condition'],r['memory'],r['partner'],r['episodes'])==(task,c,m,p,e)]
            name={'single':'מפגש יחיד','repeated':'סיום ידוע','continuing':'סיום לא ידוע'}[c]+(' ללא זיכרון' if not m else '')+(' מול שותף הדדי מתוכנת' if p=='reciprocal' else ' — שני לומדים')
            html.append(f'<p><b>{name}, {e:,} אפיזודות:</b> שיעור העזרה של הלומד הראשון: '+', '.join(f'{r["learner_help_rate"]*100:.2f}%' for r in rr)+' בשלושת זרעי האימון.</p>')
    html.append('<h3>האם העזרה השתלמה למסייע?</h3>')
    for task in ('passage','mapping'):
        rr=[r for r in groups if r['task']==task and r['condition']=='continuing' and r['memory'] and r['episodes']==12000 and r['partner']=='reciprocal']
        html.append('<p>'+('מעבר' if task=='passage' else 'מיפוי')+': כשכפינו עזרה במקום עבודה פרטית בפעולה הראשונה של הלומד 0, השינוי הממוצע בתועלת שלו לאורך המפגש היה '+f'{np.mean([r["learner_intervention_own_change"] for r in rr]):+.2f}'+'. המחיר המיידי היה 1.2. כאן ההחזר העתידי מסביר עזרה משתלמת; אין צורך להניח העדפה חברתית.</p>')
    html.append('''</section><section><h2>מה ניתן להסיק</h2><p>יש להפריד הצלחה ללמוד מול שותף שכבר מחזיר עזרה מהופעת הדדיות בין שני לומדים. הביקורת עם שותף מתוכנת מכניסה לסביבה תגובה חברתית, אף שאינה משנה את תגמול הלומד. היא אינה הוכחה להופעת אלטרואיזם מעצמו.</p><p>שלושה זרעי אימון, אלגוריתם עצמאי אחד, זיכרון מצומצם ותלות מלאכותית אינם מספיקים לפסילת האפשרות ללמוד הדדיות. LOLA ו־LOQA הם כיוונים קרובים לבדיקת למידה שמתחשבת בהשפעתה על השותף. הם לא מומשו כאן. אין טענת מקוריות.</p><p>בכל מודל נשמרה גם התערבות: כופים עזרה מול אי־עזרה בתחילת אותו עולם, ומשאירים לשותפים להגיב. כך ניתן להפריד מחיר מיידי ממחיר לאורך המפגש. הנתונים כוללים מבחן מול שותפים חדשים כתובים מראש; זה אינו מבחן הכללה לאוכלוסייה רחבה.</p><a href="summary.json">כל התוצאות וההתערבויות</a> · <a href="../../docs/personal_help_protocol.md">הפרוטוקול</a></section><section><h2>סרטוני מדיניות</h2>''')
    for replay in sorted(out.glob('replay*/index.html')):html.append(f'<p><a href="{replay.parent.name}/index.html">{replay.parent.name}</a></p>')
    html.append('''</section><section><h2>מקורות קרובים</h2><p><a href="https://www.cs.ox.ac.uk/people/shimon.whiteson/pubs/foersteraamas18.pdf">LOLA</a> · <a href="https://proceedings.iclr.cc/paper_files/paper/2024/file/402542c2341e5d2eadc1dd0891275901-Paper-Conference.pdf">LOQA</a> · <a href="https://proceedings.mlr.press/v283/gouru25a.html">LiveNet — מעבר וּויתור בניווט רובוטי</a></p></section></html>''')
    (out/'index.html').write_text('\n'.join(html),encoding='utf8')
    print(json.dumps(dict(models=len(groups),accounting_records=count)))

if __name__=='__main__':main()
