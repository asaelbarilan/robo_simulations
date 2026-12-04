"""Report primary greedy evaluation alongside stochastic/confidence diagnostic."""
from pathlib import Path
import argparse,base64,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();root=a.directory
    models=[json.loads(f.read_text()) for f in sorted(root.glob('ball_budget*_seed*.json'))]
    diagnostics={r['model']:r for r in json.loads((root/'policy_audit.json').read_text())['rows']}
    rows=[];references={}
    for budget in (6,18):
        refs=json.loads((root/f'references_budget{budget}.json').read_text())
        references[budget]={name:dict(goal_rate=float(np.mean([r['goal'] for r in runs])),
            material=float(np.mean([r['team_return'] for r in runs]))) for name,runs in refs.items()}
        for alpha in (0,.5,1):
            rs=[r for r in models if r['config']['movement_budget']==budget and r['alpha']==alpha]
            seed_goals=[np.mean([v['goal'] for v in r['evaluation']]) for r in rs]
            audits=[diagnostics[r['key']] for r in rs]
            rows.append(dict(budget=budget,alpha=alpha,training_replications=len(rs),
                greedy_goals=float(np.mean(seed_goals)),greedy_seed_range=[float(min(seed_goals)),float(max(seed_goals))],
                stochastic_goals=float(np.mean([v['stochastic_goal_rate'] for v in audits])),
                initial_confidence=float(np.mean([v['mean_initial_max_probability'] for v in audits])),
                no_pass_goals=float(np.mean([v['goal'] for r in rs for v in r['no_pass']])),
                material=float(np.mean([v['team_return'] for r in rs for v in r['evaluation']])),
                participants=float(np.mean([v['participants'] for r in audits for v in r['donor_counterfactual']]))))
    summary=dict(status='complete' if len(models)==18 else 'partial',models=len(models),rows=rows,references=references,
        caveat='Fixed alpha; learned carrier options only. Greedy and stochastic evaluation differ substantially; no convergence claim.')
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,budget in zip(axes,(6,18)):
        rr=[r for r in rows if r['budget']==budget];x=np.arange(3)
        ax.bar(x-.18,[r['greedy_goals'] for r in rr],.36,label='Greedy',color='#2c8bb9')
        ax.bar(x+.18,[r['stochastic_goals'] for r in rr],.36,label='Sampled policy',color='#e5a335')
        ax.axhline(references[budget]['uniform_random']['goal_rate'],color='#777',linestyle='--',label='Uniform random')
        ax.set_xticks(x,['Individual','Social .5','Team']);ax.set_ylim(0,1.08);ax.set_title(f'Movement budget {budget}m')
        ax.set_ylabel('Goal frequency');ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(root/'evaluation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,budget in zip(axes,(6,18)):
        for alpha,label in [(0,'Individual'),(.5,'Social .5'),(1,'Team')]:
            rs=[r for r in models if r['config']['movement_budget']==budget and r['alpha']==alpha]
            curve=np.mean([[float(x['goal']) for x in r['curve']] for r in rs],axis=0)
            ax.plot(np.arange(49,len(curve)),np.convolve(curve,np.ones(50)/50,'valid'),label=label)
        ax.set_title(f'Budget {budget}m');ax.set_xlabel('Training episode');ax.set_ylabel('Exploratory goal rate, rolling50');ax.legend()
    fig.tight_layout();fig.savefig(root/'learning.png',dpi=170);plt.close(fig)
    def embedded(file):return 'data:image/png;base64,'+base64.b64encode((root/file).read_bytes()).decode()
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>למידת מסירות — תוצאות ומגבלות</title><style>body{font:19px/1.85 Arial;max-width:1050px;margin:auto;padding:20px;background:#f4f7fb;color:#16243a}section{background:white;border:1px solid #cad5e2;border-radius:12px;padding:24px;margin:22px 0}img{width:100%}h1,h2{line-height:1.4}a{color:#135da5}@media(prefers-color-scheme:dark){body{background:#111a29;color:#eef5ff}section{background:#19283b;border-color:#4c607a}a{color:#91caff}}</style>',
        '<h1>משחק מסירות תלת־ממדי: הצלחה אינה כל הסיפור</h1>',
        '<p>18 אימונים, שלושה זרעי אימון לכל תנאי, 600 אפיזודות למודל. שלושה רחפנים, שתי מגבלות תנועה ושלוש מטרות. זהו משחק מסירות דרך שער, לא כדורגל מלא. בחירת הפעולה נלמדת; טיסה, כיוון זריקה, אחיזה וקבלה קבועים.</p>',
        '<section><h2>מהו הקונפליקט?</h2><p>המבקיע מקבל 10 נקודות; כל רחפן משלם על תנועתו ועל זריקותיו. במגבלת 6 מטרים הרחפן האחורי אינו יכול להבקיע לבד, אך יכול למסור לשותף. במגבלת 18 מטרים קיימת גם דרך להצליח לבד. הקרדיט האישי על הבקעה הוא בחירה ניסויית שמייצרת קונפליקט, ואינו התגמול הטבעי היחיד לצוות שבבעלות מפעיל אחד.</p><p>אין הודעות. הסוכן רואה מיקום אידאלי של שותפים בטווח 8 מטרים; המדיניות אינה משתמשת בתמונות. זהויות הרחפנים מוחלפות בין עמדות בתחילת כל אפיזודה.</p></section>',
        '<section><h2>ממצא חשוב על איכות הלמידה</h2><p>בחירה דטרמיניסטית בפעולה בעלת ההעדפה הגבוהה ביותר נתנה הצלחות רבות, אך דגימת פעולות מההתפלגות שנלמדה הצליחה פחות. בהתחלה, המדיניות האישית נתנה לפעולה המועדפת הסתברות של כ־25% — כמעט אחידה בין ארבע אפשרויות. לכן הצלחה דטרמיניסטית שלה אינה ראיה להעדפה אלטרואיסטית יציבה או להתכנסות.</p><p>המטרות החברתיות נתנו העדפה חזקה יותר לפעולות מועילות, אך גם הן אינן מדיניות סטוכסטית שהתכנסה להצלחה כמעט ודאית. נחוצים תקציב או אופטימיזציה חזקים יותר לפני מסקנה רחבה על תהליך הלמידה.</p></section>',
        '<img alt="השוואת ביצוע דטרמיניסטי וסטוכסטי" src="'+embedded('evaluation.png')+'">']
    for budget in (6,18):
        parts.append(f'<section><h2>תקציב תנועה {budget} מטרים לרחפן</h2>')
        for r in [x for x in rows if x['budget']==budget]:
            label={0:'אישי',.5:'חברתי 0.5',1:'קבוצתי'}[r['alpha']]
            parts.append(f'<p><b>{label}:</b> הצלחה דטרמיניסטית {r["greedy_goals"]:.1%}; דגימת מדיניות {r["stochastic_goals"]:.1%}; בלי פעולת המסירה הייעודית {r["no_pass_goals"]:.1%}; תועלת חומרית ממוצעת {r["material"]:.2f}.</p>')
        ref=references[budget]
        parts.append(f'<p>בקר מסירות כתוב מראש: {ref["relay"]["goal_rate"]:.0%}; בקר יחיד ללא מסירות: {ref["solo"]["goal_rate"]:.0%}; פעולה אקראית חוקית: {ref["uniform_random"]["goal_rate"]:.1%}.</p></section>')
    parts.append('<section><h2>מה מעניין בהתנהגות?</h2><p>המדיניות החברתית לעיתים מוסרת פעם אחת, ואז המקבל מתקדם וזורק לשער. הרחפן השלישי אינו נחוץ במסלול הזה. זו תוצאה של הגאומטריה והעלות: לא כפו השתתפות של כולם. בחלק מההרצות זה יעיל יותר מבקר הייחוס שמעביר דרך כל שלוש העמדות.</p><p>כאשר המוסר הראשוני משלם ומקבל אחר מבקיע, קיימת עזרה יקרה ביחס לחלופה שבה המוסר פשוט מחזיק בכדור עד הסיום. ההגדרה תלויה בכלל הקרדיט ובאופק החד־אפיזודי. המשקל החברתי נשאר קבוע, ולכן אין כאן למידת העדפה חברתית עצמאית.</p></section>')
    parts.append('<img alt="עקומות האימון" src="'+embedded('learning.png')+'"><section><h2>רינדורים מהסביבה המקורית</h2><p>זרע אימון111 וזרע הערכה970000 שנקבעו מראש, ללא בחירת ההרצה המוצלחת ביותר.</p>')
    for directory in sorted(root.glob('replay_*')):
        if (directory/'index.html').exists():parts.append(f'<p><a href="{directory.name}/index.html">{directory.name}</a></p>')
    parts.append('</section><section><h2>מקורות ומגבלות</h2><p><a href="https://arxiv.org/abs/2105.12196">From Motor Control to Team Play in Simulated Humanoid Football</a> הוא מקור קרוב להפרדת מיומנויות מתיאום; לא שוחזר כאן הניסוי שלו. מסירה ולמידה קבוצתית אינן חידוש כשלעצמן.</p><p>אין למידה של תנועת מקבל, תגובה ליריב, תפיסה מתמונה, מגע מכני או בטיחות טיסה. מגבלת התנועה אינה סוללה מכוילת. זרעי ההערכה משנים גאומטריה מעט וזהויות, ולא בודקים משימות או שותפים חדשים. ההשוואה נשענת על שלושה אימונים, ולא על מאות אימונים עצמאיים.</p><p><a href="summary.json">סיכום מספרי</a> · <a href="policy_audit.json">בדיקת התפלגויות ועלות למוסר</a> · <a href="../../docs/ball_relay_protocol.md">פרוטוקול</a></p></section></html>')
    (root/'index.html').write_text('\n'.join(parts),encoding='utf8')
    print(json.dumps(rows))

if __name__=='__main__':main()
