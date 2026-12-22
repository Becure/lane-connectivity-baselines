"""TopoAware-Bench Conn. Run with Python 3.12, NumPy and Pillow on CPU."""
import argparse
import csv
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "results"
REV = "d44dc6ef2ea873cecfbdea6a592cfdc391356683"
URL = f"https://codeload.github.com/chenxin-sdu/TopoAware-Bench/zip/{REV}"
BANDS = ("end05", "end02", "end10")  # validation ties favor 5%, then 2%
FEATURES = ("center", "edge", *BANDS)


def unpack(archive):
    # Read only known data paths. Do not run any upstream code.
    with ZipFile(archive) as z:
        for name in z.namelist():
            rel = name.split("/", 1)[-1]
            if rel == "dataset/conn_annotation.txt" or (
                    rel.startswith("dataset/VQA/connection/") and rel.endswith(".png")):
                dest = (DATA.parent / rel).resolve()
                if not dest.is_relative_to(DATA.resolve()):
                    raise ValueError('Invalid archive path')
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))


def save(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_rows():
    labels = {}
    for line in (DATA / "conn_annotation.txt").read_text().splitlines():
        scene, image, y = line.split()
        key = (scene, image)
        if key in labels:
            if labels[key] != int(y):
                raise ValueError(f"Conflicting labels for {key}")
            print("Merged duplicate", key, y)
        labels[key] = int(y)
    assert len(labels) == 298 and sum(labels.values()) == 137
    # Largest scenes first. Ties break by ID. Never use class labels here.
    sizes = Counter(s for s, _ in labels)
    loads, groups = [0]*5, {}
    for s in sorted(sizes, key=lambda k: (-sizes[k], k)):
        f = loads.index(min(loads))
        groups[s] = f
        loads[f] += sizes[s]
    assert len(sizes) == 55
    return [dict(scene=s, image=i, label=y, fold=groups[s]) for (s,i),y in labels.items()]


def nearest(a, b):
    """Closest pair in x,y pixel coordinates. Chunking bounds memory."""
    best = float("inf")
    for start in range(0, len(a), 256):
        part = a[start:start+256]
        sq = (part[:, None, 0] - b[:, 0])**2 + (part[:, None, 1] - b[:, 1])**2
        i,j = np.unravel_index(sq.argmin(), sq.shape)
        if sq[i,j] < best:
            best, pair = sq[i,j], np.array([part[i], b[j]])
    return float(np.sqrt(float(best))), pair


def summarize(mask):
    points = np.column_stack(np.nonzero(mask))[:, ::-1].astype(float)
    if not len(points):
        raise ValueError("Empty mask")
    center = points.mean(0)
    # Interior points cannot realize the minimum distance to another mask.
    inner = np.zeros_like(mask)
    inner[1:-1,1:-1] = (mask[1:-1,2:] & mask[1:-1,:-2] &
                         mask[2:,1:-1] & mask[:-2,1:-1])
    edge = np.column_stack(np.nonzero(mask & ~inner))[:, ::-1].astype(np.int32)
    # The eigenvector with the larger eigenvalue is the long axis.
    u = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    proj = (points - center) @ u
    fraction = (proj-proj.min()) / np.ptp(proj)
    parts = dict(center=center[None, :], edge=edge)
    for key in BANDS:
        q = int(key[-2:])/100
        parts[key] = np.array([points[fraction <= q].mean(0),
                               points[fraction >= 1-q].mean(0)])
    return parts


def extract(path):
    with Image.open(path) as im:
        assert im.size == (775, 1540)
        r,g,b = np.asarray(im.convert("RGB")).transpose(2,0,1)
        gm, bm = (r==0) & (g==128) & (b==0), (r==0) & (g==0) & (b==255)
        if not gm.any() or not bm.any():
            return {k:(2000.,None) for k in FEATURES}, 0  # beyond the diagonal
        green, blue = summarize(gm), summarize(bm)
    return {key:nearest(green[key],blue[key]) for key in FEATURES}, int(gm.sum()+bm.sum())


def fit(x, y):
    """One-split classifier: d <= threshold. Optimize train balanced accuracy."""
    values = np.unique(x[x<2000])
    cut = np.r_[-1., (values[1:]+values[:-1])/2, values[-1]]
    votes = x[:, None] <= cut
    # Equivalent to maximizing TPR + TNR. Integer scores avoid float ties.
    score = votes[y==1].sum(0)*(y==0).sum() - votes[y==0].sum(0)*(y==1).sum()
    return float(cut[score.argmax()])


def metrics(y, p):
    tn,fp,fn,tp = map(int, np.bincount(2*y+p, minlength=4))
    tpr,tnr = tp/(tp+fn),tn/(tn+fp)
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,accuracy=(tp+tn)/len(y),
                precision=tp/max(1,tp+fp), recall=tpr,specificity=tnr,
                f1=2*tp/max(1,2*tp+fp+fn),balanced=(tpr+tnr)/2)


def evaluate(rows):
    y = np.array([a['label'] for a in rows])
    folds = np.array([a['fold'] for a in rows])
    x = {k:np.array([a[k] for a in rows]) for k in FEATURES}
    pred = {k:np.full(len(y),-1) for k in ('majority',*FEATURES,'endpoint')}
    log, per_fold = [], []
    for f in range(5):
        test, val = folds==f, folds==(f+1)%5
        train = ~(test|val)
        assert all(len(np.unique(y[m]))==2 for m in (train,val,test))
        cuts = {k:fit(x[k][train],y[train]) for k in FEATURES}
        valid = {k:metrics(y[val],(x[k][val]<=cuts[k]).astype(int))['balanced']
                 for k in BANDS}
        chosen = max(BANDS, key=valid.get)
        log.append(dict(test_fold=f,val_fold=(f+1)%5,n_train=train.sum(),
                        n_val=val.sum(),n_test=test.sum(),test_pos=y[test].sum(),
                        chosen=chosen,threshold=cuts[chosen],**cuts,
                        **{'val_'+k:v for k,v in valid.items()}))
        pred['majority'][test] = int(y[train].mean() > .5)
        for k in FEATURES:
            pred[k][test] = (x[k][test] <= cuts[k])
        pred['endpoint'][test] = pred[chosen][test]
        for j in np.where(test)[0]:
            rows[j].update(chosen=chosen, distance=x[chosen][j], threshold=cuts[chosen])
        for k,p in pred.items():
            per_fold.append(dict(fold=f,model=k,**metrics(y[test],p[test])))
    lines = []
    for k,p in pred.items():
        assert np.all(p>=0)
        by_scene = defaultdict(list)
        for row, vote in zip(rows,p):
            row['pred_'+k] = int(vote)
            by_scene[row['scene']].append(int(vote)==row['label'])
        lines.append(dict(model=k,**metrics(y,p),
                          scene_acc=np.mean([np.mean(a) for a in by_scene.values()])))
        print(f"{k:10s} ACC {lines[-1]['accuracy']:.4f} BA {lines[-1]['balanced']:.4f}")
    save("thresholds.csv",log)
    save("by_fold.csv",per_fold)
    save("summary.csv",lines)
    complete = x['center']<2000
    save("complete_only.csv",[dict(model=k,**metrics(y[complete],p[complete]))
                              for k,p in pred.items()])
    save("predictions.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--download',action='store_true',help='Fetch pinned repository')
    mode.add_argument('--archive',type=Path,help='Local repository ZIP instead')
    mode.add_argument('--quick',action='store_true',help='Reuse locally generated results/features.csv')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.quick:
        if not (OUT/'features.csv').is_file():
            parser.error('Run --download or --archive first to produce results/features.csv')
        with (OUT/'features.csv').open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for k in ('label','fold'):
                row[k] = int(row[k])
            for k in FEATURES:
                row[k] = float(row[k])
    else:
        if args.download:
            archive = ROOT/'data'/'topo.zip'
            archive.parent.mkdir(exist_ok=True)
            urlretrieve(URL,archive)
            unpack(archive)
        elif args.archive:
            unpack(args.archive)
        rows = load_rows()
        for row in rows:
            path = DATA/'VQA'/'connection'/row['scene']/(row['image']+'.png')
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            distances, row['area'] = extract(path)
            for key,(dist,_) in distances.items():
                row[key] = dist
        save("features.csv",rows)
    assert len(rows)==len({r['sha256'] for r in rows})==298
    for field in ('scene','image'):
        seen = {}
        for row in rows:
            key = row[field].split('-')[0]
            assert seen.setdefault(key,row['fold'])==row['fold']
    evaluate(rows)


if __name__ == '__main__':
    main()
