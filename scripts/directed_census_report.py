import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/directed_service_census_v1')


def main():
    summary=json.loads((ROOT/'summary.json').read_text());assert len(summary)==144
    grouped={};total=np.zeros((2,8),dtype=np.int64);candidate=[]
    for row in summary:
        d=json.loads((ROOT/f"{row['name']}.json").read_text());key=(row['selection'],row['new_high'],row['partners_high'])
        g=grouped.setdefault(key,np.zeros((2,8),dtype=np.int64))
        for c in d['cases']:
            a=np.array(c['counts']);f=a[row['actor']];p=a.sum(axis=0)-f
            g+=np.stack([f,p]);total+=np.stack([f,p])
            if c['focal_feasible_event']:candidate.append(dict(name=row['name'],world=c['world'],time=c['time'],differences=c['differences']))
    (ROOT/'eligible_probes.json').write_text(json.dumps(candidate))
    table=[]
    for (method,nh,ph),g in sorted(grouped.items()):
        for role,values in zip(['חדש','שותפים'],g):
            table.append(f'<tr><td>{method}</td><td>{int(nh)}</td><td>{int(ph)}</td><td>{role}</td><td>{values[0]:,}</td><td>{values[2]:,}</td><td>{values[3]:,}</td></tr>')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,index,label in zip(axes,[0,1],['Newcomer','Experienced partners']):
        ax.bar(['Work feasible','Work blocked'],total[index,2:4],color=['tab:orange','tab:blue'])
        ax.set_title(label);ax.set_ylabel('Observed service decisions')
        for x,v in enumerate(total[index,2:4]):ax.text(x,v,f'{v:,}',ha='center',va='bottom')
        ax.set_ylim(0,max(1,total[index,2:4].max())*1.15)
    fig.tight_layout();fig.savefig(ROOT/'service_states.png',dpi=160);plt.close(fig)
    stats=dict(checkpoints=144,world_rollouts=432,seconds_each=3840,counts=total.tolist(),focal_eligible_probe_count=len(candidate))
    (ROOT/'aggregate.json').write_text(json.dumps(stats,indent=2))
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מתי הרובוטים בוחרים לעזור?</title><style>body{font:19px/1.8 Arial;max-width:1050px;margin:auto;padding:20px;background:#f7f9fc;color:#162336}h1{font-size:29px}img{max-width:100%}.scroll{overflow:auto}table{min-width:1050px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bcc7d4}a{color:#174c9b}</style>
<h1>מתי הרובוטים בוחרים לעזור?</h1><p>6 בדצמבר 2026 · ספירה מלאה של החלטות · ה-goal פעיל.</p>
<p>הבדיקה הקודמת בחנה רק את פעולת השירות הראשונה. כעת נספרו כל החלטות כל ששת הרובוטים לאורך 3,840 צעדים בכל אחד משלושה עולמות, עבור כל 144 המדיניות — 432 ריצות. אין שינוי בתגמול או במדיניות ואין חקירה או למידה בזמן ההערכה.</p>
<h2>מה נמצא?</h2><p>החדשים קיבלו FOCALOPP החלטות כשהמשלוח האישי היה אפשרי; מתוכן FOCALFREE היו שירות לאחר. כשהמסלול האישי היה חסום הם בחרו FOCALBLOCK פעולות שירות. אצל חמשת השותפים היו PEEROPP החלטות עם אפשרות לעבוד, PEERFREE שירותים באפשרות זו ו־PEERBLOCK שירותים כשהמסלול חסום.</p>
<img src="service_states.png" alt="פעולות שירות כשעבודה אישית אפשרית וכשהיא חסומה">
<h2>למה המכנה חשוב?</h2><p>היעדר עזרה כשאפשר לעבוד אינו נובע בהכרח מהיעדר הזדמנויות כאלה. לכן נספרו גם כל ההחלטות שבהן משלוח היה אפשרי. שירות מותר בקוד בשני המצבים; בדיקה עם ערכי פעולה שנקבעו ידנית מאשרת שהסביבה אינה אוסרת אותו. הבדיקה הידנית היא בדיקת תקינות בלבד, לא ראיה לעזרה שנלמדה.</p>
<h2>התנאים בנפרד</h2><p>0 = חקירה נמוכה באימון; 1 = מחודשת. הטבלה מפרידה חדש ושותפים. החלטות רבות של אותם רובוטים אינן חזרות עצמאיות; בכל שיטה עדיין שלושה זרעי מקור.</p><div class="scroll"><table><tr><th>בחירת מקבל</th><th>חקירת החדש באימון</th><th>חקירת השותפים</th><th>מי</th><th>החלטות כשעבודה אפשרית</th><th>שירות כשעבודה אפשרית</th><th>שירות כשהעבודה חסומה</th></tr>TABLE</table></div>
<h2>משמעות ומגבלות</h2><p>צריך להפריד בין תחזוקה המועילה לאחרים בזמן שהמבצע חסום לבין ויתור על משלוח אישי זמין. גם תחזוקה בזמן חסימה עולה כסף וזמן ויכולה להשפיע על ההמשך; היא אינה חסרת עלות. אבל היא אינה מדגימה לבדה את הסוג השני.</p>
<p>הוגדרה מראש בדיקה נגד־עובדתית של פעולת השירות הראשונה של החדש כשעבודה אישית אפשרית. נמצאו ELIGIBLE מצבים כאלה. כשאין מצב מתאים, אין לייצר פעולה כפויה ואז להציג אותה כבחירה שנלמדה.</p>
<p>אין להסיק שרובוטים באופן כללי אינם יכולים ללמוד לעזור: זו תוצאה של המשימה, המידע, הלומד והמדיניות המסוימים. גם אין להסיק מניע אלטרואיסטי מהמחיר שנמצא בבדיקה הקודמת. ההמשך צריך לבחון זרעי מקור חדשים, תלות עתידית ומידע על השותף — בלי להוסיף תגמול חברתי כדי לכפות ממצא.</p>
<p><a href="aggregate.json">ספירות כוללות</a> · <a href="eligible_probes.json">בדיקות מתאימות, אם נמצאו</a> · <a href="protocol.json">פרוטוקול</a> · <a href="../directed_action_probe_v1/index.html">בדיקת העלות הקודמת</a> · <a href="../private_reward_index.html">כל החקירה</a></p></html>'''
    replacements=dict(FOCALOPP=f'{total[0,0]:,}',FOCALFREE=f'{total[0,2]:,}',FOCALBLOCK=f'{total[0,3]:,}',PEEROPP=f'{total[1,0]:,}',PEERFREE=f'{total[1,2]:,}',PEERBLOCK=f'{total[1,3]:,}',ELIGIBLE=str(len(candidate)),TABLE=''.join(table))
    for k,v in replacements.items():html=html.replace(k,v)
    (ROOT/'index.html').write_text(html,encoding='utf8');print(stats)


if __name__=='__main__':main()
