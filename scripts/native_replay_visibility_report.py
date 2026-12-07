"""Render recorded sensing coverage without claiming local-policy performance."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples/native_replay_visibility_v1'


def main():
    data = json.loads((OUT/'result.json').read_text())
    assert len(data['results']) == 4
    names = ['הסרטון עם בחירת מקבל אקראית', 'הסרטון עם בחירת מקבל נלמדת',
             'השוואת פעולה עם זיכרון: ענף 0', 'השוואת פעולה עם זיכרון: ענף 1']
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    cards = []
    for i, (ax, row, name) in enumerate(zip(axes.flat, data['results'], names)):
        assert hashlib.sha256((ROOT/row['source']).read_bytes()).hexdigest() == row['source_sha256']
        radii = [r['radius_m'] for r in row['radii']]
        for metric, label in [('gauge_coverage', 'Other route gauges'), ('peer_coverage', 'Visible peers'),
                              ('service_coverage', 'Attributable service activity')]:
            if any(r[metric] is not None for r in row['radii']):
                ax.plot(radii, [100*r[metric] for r in row['radii']], marker='o', label=label)
        ax.set(title=f'Saved replay {i+1}', xlabel='Ideal sensing radius (m)', ylabel='Observer-frame coverage (%)', ylim=(0, 103))
        ax.legend(fontsize=8)
        items = []
        for r in row['radii']:
            service = 'לא מוגדר: אין פעילות שירות בפריימים האלה' if r['service_coverage'] is None else f'{100*r["service_coverage"]:.1f}% ({r["visible_service_frames"]}/{r["service_observer_frame_opportunities"]})'
            items.append(f'<li>טווח {r["radius_m"]:g} מטר: מדדי עומס של אחרים {100*r["gauge_coverage"]:.1f}%; עמיתים {100*r["peer_coverage"]:.1f}%; פעילות שירות: {service}.</li>')
        link = '../../' + row['source'].replace('trace.json', 'index.html')
        assert (OUT/link).resolve().is_file(), link
        cards.append(f'<section><h2>{name}</h2><p>{row["frames"]} תמונות מצב, מזמן {row["first_time"]} עד {row["last_time"]}.</p><ul>{"".join(items)}</ul><a href="{link}">הסרטון המקורי</a></section>')
    fig.suptitle('Offline visibility of existing replays; not retrained local policies')
    fig.tight_layout()
    fig.savefig(OUT/'coverage.png', dpi=150)
    plt.close(fig)
    page = '''<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>מה הרובוט יכול לראות?</title><style>:root{color-scheme:light}*{box-sizing:border-box}body{background:#f3f6fb;color:#182536;font:18px/1.8 Arial;margin:0}main{max-width:950px;margin:auto;padding:16px}section{background:white;border:1px solid #cad3df;border-radius:12px;padding:18px;margin:16px 0}h1{font-size:28px}h2{font-size:23px}img{max-width:100%;height:auto}a{color:#07549a;overflow-wrap:anywhere}li{margin:10px 0}</style><main><h1>מה רובוט היה רואה במסלולים שכבר שמרנו?</h1><section><p>הפעלנו מסכת חישה בטווחי 1, 3, 5 ו־10 מטר על ארבעת המסלולים השמורים בסרטוני השירות. לא אימנו מחדש ולא שינינו את פעולות הרובוטים.</p><p>בטווח 5 מטר, בשלושת המסלולים הכוללים פעילות שירות, נראו 50.7%–58.0% מהזדמנויות הצפייה בפעילות. המסלול הרביעי אינו כולל פעילות שירות ולכן השיעור בו לא מוגדר. אי־צפייה בעזרה אינה ראיה שהעמית לא עזר.</p><p>המכנה הוא מספר צמדי צופה–רגע שבהם עמית פעל ליד עמדת שירות; כל עמית יכול להיצפות בידי חמישה אחרים. זו אינה ספירת אירועי עזרה נפרדים, רובוטים שקיבלו עזרה או חזרות בלתי תלויות.</p></section><section><a href="coverage.png"><img src="coverage.png" alt="שיעורי נראות לפי טווח חישה בכל ארבעת המסלולים"></a></section>'''
    page += ''.join(cards)
    page += '''<section><h2>מה הבדיקה אינה מוכיחה?</h2><p>אלה סרטוני הדגמה שנשמרו בעבר, לא מדגם מייצג של אימונים. המדיניות המקורית פעלה עם המידע שהיה לה אז; אי אפשר להסיק מכאן מה הייתה לומדת עם חישה מקומית. החיישן כאן אידאלי, ללא קירות, מצלמה, רעש או טעויות בזיהוי. פעילות שירות נצפית אינה הוכחה להעברת משאב בפועל, ותמונת המצב בסוף השירות עשויה כבר להציג מצב חזרה.</p><p><a href="result.json">כל הספירות וחתימות המקורות</a> · <a href="../private_reward_index.html">דף המחקר</a></p></section></main></html>'''
    (OUT/'index.html').write_text(page, encoding='utf-8')
    print('Visibility report rendered; visual QA pending.')


if __name__ == '__main__':
    main()
