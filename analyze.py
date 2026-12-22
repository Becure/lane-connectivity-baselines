"""Paired out-of-fold comparisons, resampling scenes as intact clusters."""
from run import OUT, save
import csv
import numpy as np

def compare():
    with (OUT/'predictions.csv').open() as f:
        rows = list(csv.DictReader(f))
    cells = []
    changes = []
    for scene in sorted(set(r['scene'] for r in rows)):
        part = [r for r in rows if r['scene']==scene]
        y, edge, end = [np.array([int(r[k]) for r in part])
                        for k in ('label','pred_edge','pred_endpoint')]
        cells.append([sum(y==1),sum(y==0),sum((end-edge)*y),sum((edge-end)*(1-y))])
        changes.append(dict(scene=scene,n=len(part),fold=part[0]['fold'],
            fixed_pos=sum((y==1)&(edge==0)&(end==1)),
            fixed_neg=sum((y==0)&(edge==1)&(end==0)),
            lost_pos=sum((y==1)&(edge==1)&(end==0)),
            lost_neg=sum((y==0)&(edge==0)&(end==1)),
            errors=sum(y!=end),gain=sum(y==end)-sum(y==edge)))
    save('paired.csv', changes)
    # This interval describes the fixed held-out predictions, without refitting.
    rng = np.random.default_rng(2026)
    n = len(cells)
    sample = np.array(cells)[rng.integers(n,size=(10000,n))].sum(axis=1)
    pos, neg, d_tp, d_tn = sample.T
    assert min(pos)>0 and min(neg)>0
    interval = np.quantile(50*(d_tp/pos+d_tn/neg),[.025,.975])
    gain = np.array([r['gain'] for r in changes])
    totals = {key:sum(r[key] for r in changes) for key in
              ('fixed_pos','fixed_neg','lost_pos','lost_neg','errors','gain')}
    stats = dict(**totals,better=sum(gain>0),tied=sum(gain==0),worse=sum(gain<0),
                 low_pp=interval[0],high_pp=interval[1])
    save('comparison.csv',[stats])
    print((OUT/'comparison.csv').read_text())
    # Post-hoc diagnostic on complete test images only. Never used by fit().
    sizes = np.array([int(r['area']) for r in rows])
    q = np.quantile(sizes[sizes>0],.75)
    groups = []
    for name,mask in [('small',(sizes>0)&(sizes<=q)),('large',sizes>q)]:
        part = [r for r,m in zip(rows,mask) if m]
        for method in ('edge','endpoint'):
            groups.append(dict(group=name,method=method,q75=q,n=len(part),
                scenes=len({r['scene'] for r in part}),
                pos=sum(int(r['label']) for r in part),
                fn=sum(r['label']=='1' and r['pred_'+method]=='0' for r in part),
                fp=sum(r['label']=='0' and r['pred_'+method]=='1' for r in part)))
    save('area.csv',groups)
    print((OUT/'area.csv').read_text())

if __name__=='__main__':
    compare()
