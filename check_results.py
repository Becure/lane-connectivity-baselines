"""Independent offline replay from the feature table. Python standard library only."""
from pathlib import Path
from collections import Counter
import csv
import math

ROOT = Path(__file__).resolve().parent
BANDS = ('end05', 'end02', 'end10')


def read(file):
    with (ROOT/file).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def confusion(y, votes):
    counts = Counter(zip(y, votes))
    return [counts[(i, j)] for i in (0, 1) for j in (0, 1)]


def score(y, votes):
    tn, fp, fn, tp = confusion(y, votes)
    return 0.5 * (tp/(tp+fn) + tn/(tn+fp))


def votes(rows, feature, threshold):
    return [int(float(r[feature]) <= threshold) for r in rows]


def labels(rows):
    return [int(r['label']) for r in rows]


def train(rows, feature):
    values = sorted({float(r[feature]) for r in rows if float(r[feature]) < 2000})
    candidates = [-1] + [(a+b)/2 for a,b in zip(values,values[1:])] + [values[-1]]
    y = labels(rows)
    # Directly evaluate the metric, independently of run.py's vectorized score.
    return max(candidates,key=lambda t: round(score(y,votes(rows,feature,t)),12))


def key(r):
    return r['scene'], r['image']


def check():
    rows = read('results/features.csv')
    saved = {key(r):r for r in read('results/predictions.csv')}
    cuts = read('results/thresholds.csv')
    assert len(rows) == len(saved) == len({r['sha256'] for r in rows}) == 298
    assert len({r['scene'] for r in rows}) == 55
    assert sum(labels(rows)) == 137
    predictions = {k:{} for k in ('majority','center','edge',*BANDS,'endpoint')}
    for k in range(5):
        test = [r for r in rows if int(r['fold'])==k]
        val = [r for r in rows if int(r['fold'])==(k+1)%5]
        training = [r for r in rows if int(r['fold']) not in (k,(k+1)%5)]
        for group in (lambda r:r['scene'],lambda r:r['image'].split('-')[0]):
            sets = [{group(r) for r in part} for part in (training,val,test)]
            assert len(set.union(*sets))==sum(map(len,sets))
        thresholds = {f:train(training,f) for f in ('center','edge',*BANDS)}
        for f,t in thresholds.items():
            assert math.isclose(t,float(cuts[k][f]),abs_tol=1e-6)
        chosen = max(BANDS,key=lambda f:score(labels(val),votes(val,f,thresholds[f])))
        assert chosen == cuts[k]['chosen']
        majority = int(sum(labels(training))*2>len(training))
        for r in test:
            assert r['label'] == saved[key(r)]['label']
            for name, result in predictions.items():
                f = chosen if name=='endpoint' else name
                p = majority if f=='majority' else votes([r],f,thresholds[f])[0]
                assert p == int(saved[key(r)]['pred_'+name])
                result[key(r)] = p
        print(f"Test fold {k}: {len(test)} images, {chosen}, threshold {thresholds[chosen]:.2f} px")
    print()
    for line in read('results/summary.csv'):
        name = line['model']
        pred = [predictions[name][key(r)] for r in rows]
        matrix = confusion(labels(rows),pred)
        assert matrix == [int(line[x]) for x in ('TN','FP','FN','TP')]
        right = matrix[0]+matrix[3]
        ba = score(labels(rows),pred)
        assert math.isclose(ba,float(line['balanced']))
        print(f"{name:10} {right:3}/298 correct   balanced accuracy {100*ba:5.2f}%")
    changed = Counter()
    for r in rows:
        row_id = key(r)
        if predictions['edge'][row_id]!=predictions['endpoint'][row_id]:
            changed['fixed' if predictions['endpoint'][row_id]==int(r['label']) else 'lost']+=1
    assert changed == {'fixed':41, 'lost':16}
    print()
    print("PASS: five grouped splits, 298 predictions per model and all confusion matrices agree.")
    print("Endpoint vs edge: 41 corrected, 16 new errors, 25 net additional correct answers.")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O so validation assertions remain enabled.")
    check()
