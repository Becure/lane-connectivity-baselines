"""Build a portable interactive viewer from four original test images and predictions."""
from run import DATA, OUT, ROOT, extract
import base64
import csv
import json


def build():
    with (OUT/'predictions.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (OUT/'thresholds.csv').open() as f:
        thresholds = list(csv.DictReader(f))
    with (OUT/'summary.csv').open() as f:
        stats = {}
        for row in csv.DictReader(f):
            stats[row['model']] = dict(ba=100*float(row['balanced']),
                                       fn=int(row['FN']), fp=int(row['FP']),
                                       right=int(row['TP'])+int(row['TN']))
    summary = dict(stats=stats, scenes=len({r['scene'] for r in rows}), n=len(rows))
    items = []
    for index, box in [(37,[150,350,584,790]),(26,[107,0,584,790]),
                       (254,[272,20,500,670]),(193,[507,0,265,355])]:
        row = rows[index]
        path = DATA/'VQA'/'connection'/row['scene']/(row['image']+'.png')
        distances,_ = extract(path)
        cut = thresholds[int(row['fold'])]
        item = dict(edgeT=float(cut['edge']), centerT=float(cut['center']),
                    scene=row['scene'], box=box, y=int(row['label']), q=int(row['chosen'][-2:]),
                    t=float(row['threshold']),png=base64.b64encode(path.read_bytes()).decode())
        for key,feature in [('edge','edge'),('end',row['chosen']),('center','center')]:
            d,pair = distances[feature]
            assert abs(d-float(row[feature]))<1e-6
            item[key]=[d,pair.tolist()]
        items.append(item)
    template = (ROOT/'viewer.html').read_text(encoding='utf8')
    html = template.replace('__DATA__',json.dumps(items)).replace('__STATS__',json.dumps(summary))
    (OUT/'demo.html').write_text(html, encoding='utf8')


if __name__=='__main__':
    build()
