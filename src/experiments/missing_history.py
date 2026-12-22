"""Nested, seeded masks of one invocation in 5/10/15 percent of Opt traces.

Adapted from WorkflowGeneration's immutable mining-only mask workflow. Its old
implementation masked a fraction of all events; here the sampling unit is a
trace, matching the manuscript wording. Gold scoring records remain unchanged.
"""
import copy
import hashlib
import math
import random
from src.evaluation.records import reference_trace,validate_records


def build_masks(records,seed,rates=(0.,.05,.10,.15)):
    validate_records(records)
    eligible=sorted((r for r in records if reference_trace(r)),key=lambda r:str(r['query_id']))
    if not eligible: raise ValueError('No nonempty historical traces')
    rates=list(rates)
    if rates!=sorted(set(rates)) or not rates or rates[0]!=0 or any(not 0<=r<=1 for r in rates):
        raise ValueError('Rates must start at zero and be unique/increasing within [0,1]')
    rng=random.Random(seed);rng.shuffle(eligible)
    deletion={str(r['query_id']):rng.randrange(len(reference_trace(r))) for r in eligible}
    result={}
    for rate in rates:
        count=math.floor(len(eligible)*rate+.5);affected={str(r['query_id']) for r in eligible[:count]}
        rows=[];removed=[]
        for row in records:
            trace=reference_trace(row);qid=str(row['query_id'])
            if qid in affected:
                position=deletion[qid];removed.append({'query_id':row['query_id'],'event_index':position,'invocation':trace[position]})
                trace=trace[:position]+trace[position+1:]
            rows.append({'query_id':row['query_id'],'query':row['query'],'mining_trace':copy.deepcopy(trace)})
        result[rate]={'seed':seed,'rate':rate,'mask_unit':'trace','removed_events_per_affected_trace':1,
            'eligible_nonempty_traces':len(eligible),'affected_traces':count,'actual_rate':count/len(eligible),
            'scope':'initialization mining only; Opt/Dev/test scoring references unchanged',
            'removed':removed,'records':rows}
    return result
