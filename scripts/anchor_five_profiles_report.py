"""Publish the full, independently validated anchor profile comparison only."""
from pathlib import Path
import html
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'examples/anchor_five_profiles_v4'


def main():
    subprocess.run([sys.executable,str(ROOT/'scripts/anchor_five_profiles_verify.py')],check=True)
    data=json.loads((OUT/'result.json').read_text())
    plan=json.loads((OUT/'provenance.json').read_text())['protocol']
    assert data['completed']==500 and len(data['summaries'])==5
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['אי־ודאות ממוצעת','חשיפה מצטברת','חשיפה משוקללת','מרחק מזערי']
    english=['Mean uncertainty','Raw exposure','Value-weighted exposure','Minimum separation']
    labels=[str(p) for p in plan['profiles']]
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title in zip(axes.flat,plan['metrics'],english):
        for offset,mode,color in [(-.18,'private','#2878b5'),(.18,'social','#d77a22')]:
            stats=[r['metrics'][key][mode] for r in data['summaries']]
            ax.bar([i+offset for i in range(5)],[s['mean'] for s in stats],width=.36,
                   yerr=[s['standard_error'] for s in stats],label=mode,color=color,capsize=3)
        ax.set(title=title,xticks=range(5),xticklabels=labels)
        ax.tick_params(axis='x',rotation=25)
        ax.legend()
    fig.suptitle('Declared reconstruction: 50 paired seeds per profile; mean +/- 1 SE\nNot reproduced author parameters or calibrated failure probabilities')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    cards=[]
    for i,row in enumerate(data['summaries']):
        items=[]
        for key,name in zip(plan['metrics'],names):
            m=row['metrics'][key]
            values=[]
            for label,mode in [('אישי','private'),('חברתי מוכתב','social'),('הפרש מזווג: חברתי פחות אישי','paired_social_minus_private')]:
                s=m[mode]
                values.append(f'<p>{label}: <bdi>{s["mean"]:.6f} ± {s["standard_error"]:.6f}</bdi></p>')
            items.append(f'<article><h3>{name}</h3>{"".join(values)}</article>')
        raw=''.join(f'<li>זרע {seed}: <a href="profile{i}_private_{seed}.json">אישי</a> · <a href="profile{i}_social_{seed}.json">חברתי</a></li>'
                    for seed in range(plan['seeds']['start_inclusive'],plan['seeds']['stop_exclusive']))
        cards.append(f'<section><h2>ערכי הרובוטים: <bdi>{row["values"]}</bdi></h2>{"".join(items)}<details><summary>כל 50 זוגות המסלולים</summary><ul>{raw}</ul></details></section>')
    page='''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>שחזור חמשת פרופילי המאמר</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#182536;font:18px/1.8 Arial}main{max-width:950px;margin:auto;padding:16px}section,article{background:white;padding:18px;margin:14px 0;border-radius:12px}article{border:1px solid #ccd5df}h1{font-size:28px}h2{font-size:23px}h3{font-size:20px}p{margin:8px 0}img{width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}li{margin-bottom:10px}</style><main><h1>תכנון אישי וחברתי בחמשת פרופילי המאמר</h1><section><p>500 ריצות: חמישה פרופילים שזוהו באיור 2, 50 זרעים בכל פרופיל, ושני מתכננים בכל זרע. כל הנתונים נכללו; המדדים חושבו מחדש מהמסלולים לפני יצירת הדוח.</p><p>זהו שחזור עם בחירות מימוש מפורשות: 15 צעדים, 16 איטרציות פנימיות, α=β=0.1 ורעש אתחול 0.02. הפרטים האלה לא שוחזרו מהמחברים. לכן זו אינה התאמה מלאה לניסוי המקורי. אין כאן RL או אלטרואיזם שנלמד מעצמו.</p><p>הממוצעים מוצגים עם שגיאת תקן אחת, ולא רווח סמך של 95%. הפרש שלילי באי־ודאות ובחשיפה מציין ערך נמוך יותר במתכנן החברתי; במרחק ערך חיובי מציין הפרדה גדולה יותר. חשיפה אינה הסתברות השבתה מכוילת.</p></section><section><a href="comparison.png"><img src="comparison.png" alt="ארבעת המדדים בכל חמשת הפרופילים, ממוצע ושגיאת תקן"></a></section>'''
    page+=''.join(cards)
    page+='<section><h2>מגבלות ומקור</h2><ul>'+''.join(f'<li dir="ltr">{html.escape(s)}</li>' for s in data['limits'])+'</ul><p><a href="https://arxiv.org/html/2608.28409v1">המאמר המקורי</a> · <a href="provenance.json">פרוטוקול וגרסאות</a> · <a href="result.json">סיכום נתונים</a> · <a href="../private_reward_index.html">דף המחקר</a></p></section></main></html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print('Complete500-run report rendered; visual QA still required')


if __name__=='__main__':main()
