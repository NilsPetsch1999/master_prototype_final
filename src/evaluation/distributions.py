"""Marginal distributions on non-null valid values, NULL rates separately."""
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from .integrity import SCHEMA
from .relationships import tv

IDENTIFIERS={'customer_id','customer_unique_id','order_id','product_id','seller_id'}
MASKED={('customers',c) for c in ('customer_id','customer_unique_id','customer_zip_code_prefix','customer_city','customer_state')} | {('orders','customer_id')}

def numeric(s,kind):
    if kind=='date':
        d=pd.to_datetime(s,errors='coerce',utc=True)
        return np.array([x.timestamp() for x in d.dropna()],dtype=float)
    n=pd.to_numeric(s,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
    return n[np.isfinite(n)]

def describe(a):
    if not len(a): return None
    return dict(count=len(a),mean=float(np.mean(a)),std_population=float(np.std(a)),minimum=float(np.min(a)),q25=float(np.quantile(a,.25)),median=float(np.median(a)),q75=float(np.quantile(a,.75)),maximum=float(np.max(a)))

def evaluate(data,ref):
    rows=[]
    for t,schema in SCHEMA.items():
        for c,kind in schema.items():
            a,b=ref[t][c],data[t][c]
            na,nb=int(a.isna().sum()),int(b.isna().sum())
            r=dict(table=t,column=c,kind=kind,masking_scope='transformed' if (t,c) in MASKED else 'unchanged',reference_rows=len(a),candidate_rows=len(b),reference_nulls=na,candidate_nulls=nb,reference_null_rate=na/len(a) if len(a) else None,candidate_null_rate=nb/len(b) if len(b) else None,reference_distinct=int(a.nunique()),candidate_distinct=int(b.nunique()),metric=None,distance=None,reference_excluded_nonnull=0,candidate_excluded_nonnull=0)
            r['null_rate_abs_difference']=abs(r['reference_null_rate']-r['candidate_null_rate']) if len(a) and len(b) else None
            if c in IDENTIFIERS:
                r['metric']='identifier_cardinality_only'
            elif kind.startswith('str'):
                x=Counter(a.dropna()); y=Counter(b.dropna()); r.update(metric='TVD',distance=tv(x,y))
            else:
                x,y=numeric(a,kind),numeric(b,kind)
                r.update(metric='KS',distance=float(ks_2samp(x,y,method='asymp').statistic) if len(x) and len(y) else None,reference_statistics=describe(x),candidate_statistics=describe(y),reference_excluded_nonnull=len(a)-na-len(x),candidate_excluded_nonnull=len(b)-nb-len(y),unit='unix_seconds_UTC_naive_assumption' if kind=='date' else 'original')
            rows.append(r)
    return rows
