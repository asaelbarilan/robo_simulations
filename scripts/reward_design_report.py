import argparse,base64,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    designs=[json.loads(p.read_text()) for p in sorted(root.glob('budget*_design.json'))]
    models=[]
    for path in sorted(root.glob('budget*.json')):
        m=json.loads(path.read_text())
        if 'condition' in m:models.append(m)
    if len(designs)!=6 or len(models)!=42:raise ValueError(f'Incomplete design pilot: {len(designs)} designs, {len(models)} final models')
    rows=[]
    for m in models:
        row=dict(budget=m['config']['movement_budget'],seed=m['seed'],condition=m['condition'],alpha=m['alpha'],episodes=m['episodes'])
        for mode,rr in m['evaluations'].items():
            row[mode+'_return']=float(np.mean([r['team_return'] for r in rr]))
            row[mode+'_success']=float(np.mean([r['goal'] for r in rr]))
        rows.append(row)
    summary=dict(designs=[dict(budget=d['config']['movement_budget'],seed=d['seed'],alpha=d['alpha'],trajectory=[.5]+[h['after'] for h in d['history']]) for d in designs],per_seed=rows,
        interpretation='Offline team-fitness reward design; not autonomous altruism or a novel method',status='complete')
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,budget in zip(axes,(6,18)):
        for d in summary['designs']:
            if d['budget']==budget:ax.plot(range(5),d['trajectory'],marker='o',label=str(d['seed']))
        ax.set_title(f'Budget {budget}m');ax.set_ylim(0,1);ax.set_xlabel('Outer update');ax.set_ylabel('Reward coefficient alpha');ax.legend(title='Outer seed')
    fig.tight_layout();fig.savefig(root/'coefficients.png',dpi=170);plt.close(fig)
    conditions=['learned','fixed0_600','fixed0.5_600','fixed1_600','fixed0_2200','fixed0.5_2200','fixed1_2200']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,budget in zip(axes,(6,18)):
        for i,condition in enumerate(conditions):
            rr=[r for r in rows if r['budget']==budget and r['condition']==condition]
            v=[r['stochastic_return'] for r in rr]
            ax.bar(i,np.mean(v),color='#2e8bba' if i==0 else '#aabac9');ax.scatter([i]*3,v,color='#263d53',s=20)
        ax.set_xticks(range(7),['Learned','Own600','.5 600','Team600','Own2200','.5 2200','Team2200'],rotation=40,ha='right')
        ax.set_title(f'Budget {budget}m');ax.set_ylabel('Sampled-policy team material return')
    fig.tight_layout();fig.savefig(root/'performance.png',dpi=170);plt.close(fig)
    def embedded(name):return 'data:image/png;base64,'+base64.b64encode((root/name).read_bytes()).decode()
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>למידת משקל חברתי</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;background:#f3f7fb;color:#17263b}section{padding:24px;background:white;border-radius:12px;margin:20px 0}img{width:100%}a{color:#165e9b}h1,h2{line-height:1.4}@media(prefers-color-scheme:dark){body{background:#101a29;color:#eef5ff}section{background:#1c2b40}a{color:#9bd1ff}}</style><h1>למידת משקל חברתי תחת מטרה שהוגדרה מראש</h1>',
        '<section><h2>הממצא בפיילוט</h2><p>בשני תנאי המשחק, התועלת הממוצעת עם משקל שנלמד הייתה נמוכה מזו של תגמול קבוצתי ישיר שקיבל 2,200 אפיזודות אימון. ההבדלים קטנים ונשענים על שלושה זרעים; לא נערך מבחן שקילות. לכן לא התקבלה כאן ראיה ליתרון של מנגנון בחירת המשקל על פני הבסיס הקבוצתי בתקציב האימון המקביל.</p></section>',
        '<p>כאן נלמד גם משקל התגמול, אבל בתהליך חיצוני שתפקידו לשפר תפוקה קבוצתית. זו אופטימיזציה של עיצוב התגמול, ולא הוכחה שרחפן בעל מטרה אישית פיתח העדפה לזולת. המשקל מוקפא בזמן הביצוע.</p>',
        '<section><h2>הניסוי</h2><p>בכל אחד משני תנאי משחק המסירות, שלושה זרעים עצמאיים של תהליך חיצוני התחילו ממשקל 0.5. בארבעה עדכונים נבדקו בכל פעם שני משקלים סמוכים, באמצעות אימונים חדשים של 200 אפיזודות והערכה על 20 עולמות אימות. הכיוון לעדכון נקבע לפי תועלת הצוות. לאחר מכן אומנה מדיניות חדשה ל־600 אפיזודות במשקל שנלמד.</p><p>הושוו משקלים קבועים 0, 0.5 ו־1, ב־600 וגם ב־2,200 אפיזודות. התקציב הארוך שווה למספר אפיזודות האימון שהושקעו במסלול הלמידה החיצונית כולו, אך למסלול החיצוני היו בנוסף 160 אפיזודות אימות. זו אינה השוואה של מספר כולל זהה של צעדי סביבה.</p><p>עולמות המבחן הסופי לא שימשו לעדכון משקל או בחירת מודל. שני התנאים קיבלו משקלים נפרדים; לא נלמד כאן מנגנון שמכליל למצבים חדשים.</p></section>',
        '<img alt="מסלולי שינוי המשקל בשלושה זרעים" src="'+embedded('coefficients.png')+'">',
        '<img alt="תועלת הצוות מול תגמולים קבועים ותקציבים שונים" src="'+embedded('performance.png')+'">']
    labels={'learned':'משקל שנלמד','fixed0_600':'אישי, 600','fixed0.5_600':'חברתי 0.5, 600','fixed1_600':'קבוצתי, 600','fixed0_2200':'אישי, 2,200','fixed0.5_2200':'חברתי 0.5, 2,200','fixed1_2200':'קבוצתי, 2,200'}
    for budget in (6,18):
        ds=[d for d in summary['designs'] if d['budget']==budget]
        parts.append(f'<section><h2>תקציב תנועה {budget} מטרים</h2><p>משקלים סופיים: '+', '.join(f'{d["alpha"]:.3f}' for d in ds)+'.</p>')
        for condition in conditions:
            rr=[r for r in rows if r['budget']==budget and r['condition']==condition]
            mean=np.mean([r['stochastic_return'] for r in rr]);success=np.mean([r['stochastic_success'] for r in rr])
            parts.append(f'<p><b>{labels[condition]}:</b> תועלת קבוצתית {mean:.3f}; הצלחה בדגימת המדיניות {success:.1%}.</p>')
        parts.append('</section>')
    parts.append('<section><h2>סרטונים באותו עולם מבחן</h2><p><a href="replay_learned/index.html">משקל שנלמד בתהליך החיצוני</a> · <a href="replay_fixed1_600/index.html">תגמול קבוצתי ישיר</a>. זרע התהליך ועולם המבחן נבחרו מראש; הסרטונים אינם סיכום סטטיסטי.</p></section>')
    parts.append('<section><h2>מה זה אומר על אלטרואיזם?</h2><p>משקל חיובי אינו עדות למוטיבציה פנימית: המטרה החיצונית היא זו שנתנה ערך לתוצאה קבוצתית. יש לבדוק אם המנגנון מוסיף מעבר לתגמול קבוצתי פשוט, וכמה אימון הוא עולה. תוצאה דומה או חלשה יותר היא תוצאה מחקרית שיש לשמור.</p><p>ארבעה עדכונים והתחלה ב־0.5 אינם מוכיחים משקל מיטבי. משטחים שטוחים, רעש בדגימה ואימון פנימי קצר יכולים להסביר תנועה קטנה או לא עקבית. בנוסף, המטרה החיצונית העריכה אימונים של 200 אפיזודות, והמדיניות הסופית אומנה 600; אופטימיזציה של האימון הקצר אינה מבטיחה משקל טוב ביותר לתקציב אחר.</p><p>לא נבדקה כאן למידה של העדפות תחת מטרות אישיות בלבד וללא מנגנון חיצוני שמעדיף תוצאה קבוצתית. השאלה הזו נשארת פתוחה. ההשוואה נוגעת למשחק הזה, לא לכל המשימות או לבטיחות רובוטים כלליים.</p><p><a href="https://arxiv.org/abs/2006.06051">LIO</a> ו־<a href="https://arxiv.org/abs/2105.12196">למידת כדורגל</a> הם מקורות קרובים לשאלת התמריצים והמשקלים; האלגוריתמים שלהם לא שוחזרו. <a href="summary.json">כל תוצאות הזרעים</a> · <a href="../../docs/reward_design_protocol.md">פרוטוקול</a></p></section></html>')
    (root/'index.html').write_text('\n'.join(parts),encoding='utf8')
    print(json.dumps(summary['designs']))


if __name__=='__main__':main()
