"""Paired query statistics with explicit families and estimators.

The paper does not identify the exact paired test or Cohen-d variant. This
implementation reports a two-sided paired t-test, Holm correction, percentile
bootstrap CI of mean paired differences, d_z and pooled-SD d; no paper values are filled.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel


def load_scores(path):
    path=Path(path)
    if path.suffix=='.csv':
        import csv
        with path.open() as stream: rows=list(csv.DictReader(stream))
    else: rows=[json.loads(line) for line in path.read_text().split('\n') if line.strip()]
    result={}
    for row in rows:
        qid=str(row['query_id'])
        if qid in result: raise ValueError('Duplicate scored query_id: '+qid)
        es=row.get('answer_score',row.get('score',row.get('ES')))
        tc=row.get('tool_score',row.get('TC'))
        values={'ES':float(es) if es is not None else None,'TC':float(tc) if tc is not None else None}
        if values['ES'] is None or any(x is not None and (not math.isfinite(x) or not 0<=x<=1) for x in values.values()):
            raise ValueError('Missing/nonfinite/out-of-range score')
        result[qid]=values
    if not result: raise ValueError('No scored records')
    return result


def holm(pvalues):
    ordered=sorted(range(len(pvalues)),key=lambda i:pvalues[i])
    result=[0.]*len(pvalues);previous=0.
    for rank,index in enumerate(ordered):
        previous=max(previous,min(1.,(len(pvalues)-rank)*pvalues[index]))
        result[index]=previous
    return result


def paired_statistics(candidate,baseline,seed=20260518,resamples=10000):
    x,y=np.asarray(candidate,dtype=float),np.asarray(baseline,dtype=float)
    if x.shape!=y.shape or x.ndim!=1 or len(x)<2: raise ValueError('Need at least two paired scores')
    if resamples<100: raise ValueError('At least 100 bootstrap resamples are required')
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Nonfinite scores')
    delta=x-y;mean=float(delta.mean());sd=float(delta.std(ddof=1))
    p=float(ttest_rel(x,y).pvalue) if sd else (1. if mean==0 else 0.)
    rng=np.random.default_rng(seed);means=[]
    for offset in range(0,resamples,1000):
        indices=rng.integers(0,len(delta),size=(min(1000,resamples-offset),len(delta)))
        means.extend(delta[indices].mean(axis=1).tolist())
    pooled=math.sqrt((float(x.var(ddof=1))+float(y.var(ddof=1)))/2)
    return {'n':len(x),'candidate_mean':float(x.mean()),'baseline_mean':float(y.mean()),
        'mean_difference':mean,'p_raw':p,'bootstrap_ci_95':np.quantile(means,[.025,.975]).tolist(),
        'cohens_dz':mean/sd if sd else None,'cohens_d_pooled':mean/pooled if pooled else None,
        'constant_difference':sd==0,'bootstrap_seed':seed,'bootstrap_resamples':resamples}


def compare(spec,seed=20260518,resamples=10000):
    rows=[];skipped=[]
    for item in spec:
        candidate,baseline=load_scores(item['candidate']),load_scores(item['baseline'])
        if set(candidate)!=set(baseline): raise ValueError('Paired comparisons require exactly equal query IDs')
        ids=sorted(candidate)
        for metric in ('TC','ES'):
            a=[candidate[q][metric] for q in ids];b=[baseline[q][metric] for q in ids]
            if any(v is None for v in a+b):
                if all(v is None for v in a) or all(v is None for v in b):
                    skipped.append({'domain':item['domain'],'method':item['method'],'metric':metric,'reason':'metric not applicable'})
                    continue
                raise ValueError('Partially missing paired metric')
            rows.append({'domain':item['domain'],'method':item['method'],'metric':metric,
                         **paired_statistics(a,b,seed+len(rows),resamples)})
    for row,adjusted in zip(rows,holm([r['p_raw'] for r in rows])):
        row['p_holm']=adjusted;row['significant_05']=adjusted<.05
    return {'test':'two-sided paired t-test','correction':'Holm over all supplied domain/method/metric comparisons',
            'confidence_interval':'percentile bootstrap of mean paired differences',
            'effect_sizes':'d_z uses paired-difference SD; pooled d uses sqrt((var(candidate)+var(baseline))/2)',
            'paper_original_estimators':'not specified; these are explicit reconstruction choices',
            'comparisons':rows,'not_applicable':skipped}


def coefficient_of_variation(repeats,ddof=0):
    if len(repeats)!=10 or not repeats[0] or any(set(r)!=set(repeats[0]) for r in repeats):
        raise ValueError('CV needs ten complete runs over the same query IDs')
    if ddof not in (0,1): raise ValueError('ddof must be 0 or 1')
    values={}
    for qid in sorted(repeats[0]):
        scores=np.array([r[qid]['ES'] for r in repeats],dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError('CV requires finite ES scores in [0,1]')
        mean=float(scores.mean())
        values[qid]=float(scores.std(ddof=ddof)/mean) if mean else 0.
    return {'per_query_cv':values,'mean_cv':sum(values.values())/len(values),'ddof':ddof,'all_zero_convention':'CV=0'}
