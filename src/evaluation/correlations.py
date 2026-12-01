"""Read-only dependency metrics; undefined statistics remain None."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, chi2_contingency, ks_2samp
from collections import Counter
from .relationships import tv
from .integrity import SCHEMA
from .distributions import IDENTIFIERS

MIN_PAIRS=10

def num(s):
    return pd.to_numeric(s,errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)

def measure(df,x,y,kind):
    a,b=df[x],df[y]
    if kind=='spearman': a,b=num(a),num(b)
    mask=a.notna()&b.notna(); a,b=a[mask],b[mask]; n=len(a)
    if n<MIN_PAIRS or a.nunique()<2 or b.nunique()<2: return None,n
    if kind=='spearman':
        v=spearmanr(a,b).statistic
    else:
        tab=pd.crosstab(a,b); chi=chi2_contingency(tab,correction=False)[0]
        # Bias-corrected Cramer's V, especially important for sparse categories.
        r,k=tab.shape; phi=max(0,chi/n-(k-1)*(r-1)/(n-1)); den=min(k-1-(k-1)**2/(n-1),r-1-(r-1)**2/(n-1))
        v=np.sqrt(phi/den) if den>0 else np.nan
    return (float(v) if np.isfinite(v) else None),n

def pair(a,b,x,y,kind,scope):
    v,n=measure(a,x,y,kind); w,m=measure(b,x,y,kind)
    return dict(scope=scope,x=x,y=y,metric=kind,reference_value=v,candidate_value=w,absolute_difference=abs(v-w) if v is not None and w is not None else None,reference_pairs=n,candidate_pairs=m,reference_rows=len(a),candidate_rows=len(b))

def conditional(a,b,group,value,kind,scope):
    rows=[]
    # Reference-defined groups; absent candidate group is explicitly undefined.
    for g,ar in a.dropna(subset=[group]).groupby(group,observed=True):
        br=b[b[group]==g]; x,y=ar[value].dropna(),br[value].dropna()
        if kind=='KS': x,y=num(x).dropna(),num(y).dropna()
        n,m=len(x),len(y); d=None
        if min(n,m)>=MIN_PAIRS:
            d=float(ks_2samp(x,y,method='asymp').statistic) if kind=='KS' else tv(Counter(x),Counter(y))
        rows.append(dict(scope=scope,group=group,group_value=str(g),attribute=value,metric=kind,distance=d,reference_pairs=n,candidate_pairs=m,reference_group_rows=len(ar),candidate_group_rows=len(br)))
    return rows

def evaluate(data,ref):
    pairs=[]; cond=[]
    for t,schema in SCHEMA.items():
        cols=[c for c,k in schema.items() if k in ('int','money') and c not in IDENTIFIERS]
        for i,x in enumerate(cols):
            for y in cols[i+1:]: pairs.append(pair(ref[t],data[t],x,y,'spearman',t))
    for x,y in [('customer_state','customer_city'),('customer_city','customer_zip_code_prefix')]:
        pairs.append(pair(ref['customers'],data['customers'],x,y,'cramers_v_corrected','customers'))
    cond+=conditional(ref['order_payments'],data['order_payments'],'payment_type','payment_installments','KS','order_payments')
    for col in ['order_approved_at','order_delivered_carrier_date','order_delivered_customer_date']:
        a=ref['orders'].assign(missing=ref['orders'][col].isna().astype(str)); b=data['orders'].assign(missing=data['orders'][col].isna().astype(str))
        cond+=conditional(a,b,'order_status','missing','TVD',f'orders.{col}')
    return pairs,cond
