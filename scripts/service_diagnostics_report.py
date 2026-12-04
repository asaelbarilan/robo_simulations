"""Readable failure/deviation diagnostics, preserving experiment boundaries."""
from pathlib import Path
import argparse,html,json
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('pilot',type=Path);p.add_argument('failures',type=Path);a=p.parse_args()
    failure=json.loads((a.failures/'summary.json').read_text())
    deviations=json.loads((a.pilot/'unilateral_deviations.json').read_text())
    names={'public':'שירות לאחרים','private':'שירות לעצמי','neighbor':'שירות לשכן','unnecessary':'שירות מיותר'}
    parts=['<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>אובדן סוכן ויציבות העזרה</title><style>body{font:19px/1.85 Arial;max-width:950px;margin:auto;padding:20px;background:#f5f7fb;color:#15243b}section{padding:24px;background:white;border:1px solid #cad5e2;border-radius:12px;margin:22px 0}a{color:#125caa}h1,h2{line-height:1.4}@media(prefers-color-scheme:dark){body{background:#111a28;color:#eef4ff}section{background:#19273b;border-color:#4e617c}a{color:#91caff}}</style><h1>האם העזרה עמידה ויציבה?</h1>',
        f'<p>בדיקת אובדן: {failure["status"]}; {failure["checkpoint_count"]} מדיניות מוקפאות. בדיקת סטייה: {deviations["status"]}; {len(deviations["rows"])} צירופי מדיניות וסוכן. כולן בצוות של שישה.</p>',
        '<section><h2>אובדן סוכן: מה הושווה?</h2><p>ללא אובדן, השבתת רחפן 0 בזמן 24 שניות, והשבתת רחפן 5 באותו זמן. הזהויות נקבעו מראש; שני מצבי האובדן משאירים אותה קיבולת זמן־סוכנים. המדיניות לא אומנה על השבתות. נורות התחנה מציגות תשתית ולא בריאות רחפן, ואין הודעת כשל למדיניות.</p><p>ממוצע על שלושה אימונים בכל תנאי. 20 זרעי הערכה חדשים משנים מיקום התחלה והכרעת שוויון, ואינם 20 עולמות שונים. ירידה לעומת ללא אובדן אינה כשלעצמה הוכחת חוסר הסתגלות: יש גם פחות יכולת עבודה.</p><p><a href="replay_public_social_loss0/index.html">סרטון תלת־ממד: השבתת רחפן 0, מדיניות חברתית, זרע אימון 71</a></p></section>']
    counts=[]
    for task,name in names.items():
        parts.append('<section><h2>'+name+'</h2>')
        for alpha,label in [(0,'אישי'),(.5,'חברתי 0.5'),(1,'קבוצתי')]:
            g={r['condition']:r for r in failure['groups'] if r['task']==task and r['alpha']==alpha}
            parts.append(f'<p><b>{label}:</b> ללא אובדן {g["no_loss"]["mean"]:.1f}; אובדן 0: {g["loss_0"]["mean"]:.1f}; אובדן 5: {g["loss_5"]["mean"]:.1f}.</p>')
            rs=[r for r in deviations['rows'] if r['task']==task and r['alpha']==alpha]
            count=sum(r['own_gain']>1e-8 for r in rs)
            harming=sum(r['own_gain']>1e-8 and r['team_change'] < -1e-8 for r in rs)
            counts.append(dict(task=task,alpha=alpha,tests=len(rs),private_improvements=count,team_harming_improvements=harming))
            parts.append(f'<p>סטייה חד־צדדית שיפרה רווח חומרי אישי ב־{count} מתוך {len(rs)} צירופי אימון וסוכן. ב־{harming} מהם השיפור האישי לווה בפגיעה בתוצאה הקבוצתית.</p>')
        parts.append('</section>')
    parts.append('<section><h2>פירוש בדיקת הסטייה</h2><p>לכל סוכן נבדקו כל 256 רצפי הפעולות הפתוחים של שמונת הסיבובים, כשהמדיניות של האחרים קבועה אך מגיבה לתצפיות החדשות. כל תכנית נבחרת אומתה בגלגול תלת־ממד. שיפור חומרי מוכיח שקיימת סטייה מועילה בתחום הזה; היעדר שיפור אינו מוכיח שיווי משקל מול כל מדיניות תלויה־בהיסטוריה.</p><p>במדיניות אישית, סטייה מועילה מצביעה על כך שהלמידה לא הגיעה לתגובה מיטבית בתחום שנבדק. במדיניות חברתית או קבוצתית, הגדלת הרווח הפרטי תוך החלפת המטרה אינה בהכרח כישלון: היא עשויה לבטא ויתור אישי שהמטרה החברתית מעדיפה. גם כאן אין הוכחה למניע או ללמידת העדפה חברתית.</p><p>בתנאי השירות העצמי, פעולות יכולות לשנות מידע לא רלוונטי שמדיניות האחרים רואה. לכן גם בלי תלות פיזית בתשתית, המדיניות עשויה לייצר תלות התנהגותית; הסרת המידע המיותר היא בדיקה עתידית.</p><p><a href="summary.json">תוצאות אובדן גולמיות</a> · <a href="../service_pilot_v1/unilateral_deviations.json">כל הסטיות והאימותים</a> · <a href="../../docs/service_failure_protocol.md">פרוטוקול אובדן</a> · <a href="../../docs/service_deviation_protocol.md">פרוטוקול סטייה</a></p></section></html>')
    (a.failures/'index.html').write_text('\n'.join(parts),encoding='utf8')
    (a.failures/'deviation_summary.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    print('Built diagnostics report.')

if __name__=='__main__':main()
