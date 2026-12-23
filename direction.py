"""Post-hoc polarity check. Standard library only. Do not change primary predictions."""
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent / "results"
BANDS = ("end05", "end02", "end10")
FEATURES = ("center", "edge", *BANDS)


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confusion(rows, vote):
    counts = Counter((int(r["label"]), int(vote(r))) for r in rows)
    return [counts[i,j] for i in (0,1) for j in (0,1)]


def ba(c):
    tn, fp, fn, tp = c
    return (Fraction(tn, tn+fp) + Fraction(tp, tp+fn)) / 2


def vote(row, key, cut, sense):
    x = float(row[key])
    return x < 2000 and (x <= cut if sense == "le" else x > cut)


def fit(train, key):
    values = sorted({float(r[key]) for r in train if float(r[key]) < 2000})
    cuts = [-1.] + [(a+b)/2 for a,b in zip(values,values[1:])] + [values[-1]]
    # Exact fractions. Ties favor <=, then the smaller cut.
    options = ((t,s) for s in ("le","gt") for t in cuts)
    return max(options, key=lambda pair: ba(confusion(train, lambda r: vote(r,key,*pair))))


def main():
    rows = read("features")
    baseline = read("predictions")
    assert len(rows) == len(baseline) == 298
    assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(rows,baseline))
    rules, totals = [], []
    for f in range(5):
        train = [r for r in rows if int(r["fold"]) not in (f,(f+1)%5)]
        val = [r for r in rows if int(r["fold"]) == (f+1)%5]
        test = [r for r in rows if int(r["fold"]) == f]
        for key in ("scene","image"):
            groups = [{r[key].split("-")[0] for r in part} for part in (train,val,test)]
            assert len(set.union(*groups)) == sum(map(len,groups))
        fits = {k:fit(train,k) for k in FEATURES}
        chosen = max(BANDS, key=lambda k: ba(confusion(val,lambda r: vote(r,k,*fits[k]))))
        for k in FEATURES:
            cut, sense = fits[k]
            rules.append(dict(fold=f, feature=k, direction=sense, threshold=cut, chosen=chosen))
        for r in test:
            for k in FEATURES:
                r["alt_"+k] = int(vote(r,k,*fits[k]))
            r["alt_endpoint"] = r["alt_"+chosen]
    for k in (*FEATURES,"endpoint"):
        c = confusion(rows, lambda r:r["alt_"+k])
        original = confusion(baseline,lambda r:r["pred_"+k])
        changes = sum(r["alt_"+k] != int(b["pred_"+k]) for r,b in zip(rows,baseline))
        totals.append(dict(model=k, TN=c[0], FP=c[1], FN=c[2], TP=c[3],
                           original_ba=float(ba(original)), flexible_ba=float(ba(c)), changed=changes))
        print(k, f"{100*float(ba(original)):.2f}% -> {100*float(ba(c)):.2f}%", "changed", changes)
    save("direction",totals)
    save("direction_folds",rules)
    save("direction_predictions",rows)
    print("Unique timestamps",len({r["image"].split("-")[0] for r in rows}))
    for y in ("0","1"):
        xs = [float(r["center"]) for r in rows if r["label"]==y and float(r["center"])<2000]
        print("Complete pairs",len(xs),"label",y,"median center distance",round(median(xs),2))


if __name__ == "__main__":
    main()
