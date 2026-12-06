import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('examples/private_local_history_v1')


def main():
    rows=json.loads((ROOT/'summary.json').read_text());mix=json.loads((ROOT/'mixing.json').read_text())
    assert len(rows)==20 and len(mix)==10
    fig,ax=plt.subplots(figsize=(8,4));table=''
    for history,color in [(False,'C0'),(True,'C1')]:
        for seed in range(1101,1106):
            v=sorted([r for r in rows if r['history']==history and r['seed']==seed],key=lambda r:r['step'])
            ax.plot([r['step']/1000 for r in v],[r['mean_return'] for r in v],marker='o',color=color,alpha=.65,label=('Local history' if history else 'No history') if seed==1101 else None)
            m=next(r for r in mix if r['history']==history and r['seed']==seed)
            table+=f"<tr><td>{seed}</td><td>{'עם' if history else 'ללא'}</td><td>{v[0]['mean_return']:.1f}</td><td>{v[1]['mean_return']:.1f}</td><td>{np.mean([r['team_return'] for r in m['original']]):.1f}</td><td>{np.mean([r['team_return'] for r in m['mixed']]):.1f}</td></tr>"
    ax.set(xlabel='Training seconds (thousands)',ylabel='Sum of personal returns / 1920 seconds',title='Five new seeds; own material reward only; no activity lamp');ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'history.png',dpi=160);plt.close(fig)
    html='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>זיכרון מקומי ועזרה נלמדת</title><style>body{font:19px/1.8 Arial;max-width:1000px;margin:auto;padding:20px;color:#162336;background:#f7f9fc}h1{font-size:28px}img{max-width:100%}.scroll{overflow:auto}table{min-width:750px;border-collapse:collapse}td,th{padding:10px;border:1px solid #bac6d5}a{color:#174c9b}</style>
<h1>האם מעט זיכרון משנה את העזרה שנלמדת?</h1><p>6 בדצמבר 2026. המטרה המחקרית עדיין פעילה. כל האימונים משתמשים בהכנסה האישית בלבד, ללא משקל חברתי, תגמול לעזרה או שותף מתוכנת להחזיר טובה.</p>
<p><strong>תוצאה ראשונית:</strong> אחרי 120 אלף צעדים, גרסת הזיכרון השיגה הכנסה קבוצתית גבוהה יותר בכל חמשת זוגות הזרעים שנבדקו. אחת הקבוצות ללא זיכרון כמעט הפסיקה לפעול; זה לא קרה בחמש הקבוצות עם הזיכרון. זו תוצאה על זיכרון מקומי ותזמון משאבים, לא הוכחה להעדפה אלטרואיסטית או לשיווי משקל יציב.</p>
<h2>מה זוכרים הרובוטים?</h2><p>המדיניות הבסיסית רואה את המצב והמיקום של הרובוט ואת עומס התשתית. אין נורית שמודיעה שמישהו מתחזק. לגרסת הזיכרון הוספנו רק את הפעולה הקודמת של הרובוט ואת כיוון השינוי בעומס מאז ההחלטה הקודמת. אין זיכרון של זהות שותפים, אין הודעות ואין גישה להכנסותיהם. זהו זיכרון מקומי קצר, לא מודל של כוונות או של למידת האחרים.</p>
<p>השווינו חמישה זרעי אימון חדשים, שישה רובוטים, שתי גרסאות ו־120,000 שניות רצופות. כל טבלת למידה עם זיכרון גדולה פי 12; תקציב האינטראקציה זהה אך מספר הביקורים לכל מצב אינו זהה. נקודות הבדיקה נקבעו ל־30,000 ול־120,000 ולא בחרנו את המוצלחת יותר.</p>
<img src="history.png" alt="תוצאות עם וללא זיכרון לאורך האימון">
<p>ההערכה הרגילה כוללת חמישה עולמות חדשים באורך 1,920 שניות. בדיקת הערבוב משתמשת בחמישה עולמות נוספים: החלפנו מדיניות בין אותם תפקידים בקבוצות שהתאמנו בנפרד. הקבוצות בערבוב נשארות קפואות, ואין כאן בדיקת הסתגלות לניצול.</p>
<div class="scroll"><table><tr><th>זרע</th><th>זיכרון</th><th>30 אלף</th><th>120 אלף</th><th>מקורית בעולמות הערבוב</th><th>שותפים מעורבבים</th></tr>TABLE</table></div>
<h2>תיקון למסקנת היציבות</h2><p>בזרע 1105 ללא זיכרון, התועלת ירדה מכ־2,461 אחרי 30 אלף צעדים לכ־25 אחרי 120 אלף. לכן ההצלחה שנשמרה בשלושת הזרעים הקודמים אינה מספיקה כדי לטעון ליציבות כללית. אימון נוסף אינו מבטיח שיפור במשחק עם לומדים עצמאיים.</p>
<p>גם אם גרסת הזיכרון מצליחה, אין בכך הוכחה שהסוכנים למדו הדדיות או העדפה אלטרואיסטית. המידע מהעבר עשוי רק לעזור להם לתזמן את השימוש במשאב. נדרשות בקרות נוספות והסתגלות מול שותפים לומדים לפני ייחוס ההצלחה לזיכרון חברתי.</p>
<h2>מה אומרת הספרות על מידול שותפים?</h2><p><a href="https://arxiv.org/html/2405.01035v1">LOQA</a> ממקסמת תועלת אישית אך אומדן תגובת השותף משתמש בתגמוליו. זו דרישת מידע שצריך לממש או לאמוד במפורש. אין להשוות אליה כאן כאילו כל המידע הזה זמין לרובוטים. <a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/a882dab38011264d2ca8dba3cca9faf1-Paper-Conference.pdf">POLA</a> עוסקת גם ברגישות שיטות מודעות־למידת־שותף לייצוג המדיניות. אף אחת מהן לא שוחזרה בניסוי הזה.</p>
<p><a href="protocol.json">פרוטוקול</a> · <a href="mixing.json">נתוני ערבוב</a> · <a href="../private_partner_adaptation_v1/index.html">בדיקת הסתגלות קודמת</a> · <a href="../strict_private_v1/replay_n6_alpha0/index.html">סרטון המשימה המקורית</a></p></html>'''
    (ROOT/'index.html').write_text(html.replace('TABLE',table),encoding='utf8')


if __name__=='__main__':main()
