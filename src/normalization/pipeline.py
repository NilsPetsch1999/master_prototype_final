"""Read-only input; explicit normalization and minimal composite-key repair."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from evaluation.integrity import SCHEMA, PK, FK, canonical, evaluate
from evaluation.datatypes import classify

GROUPS = {
 'customer': [('customers','customer_id'),('orders','customer_id')],
 'order': [('orders','order_id'),('order_items','order_id'),('order_payments','order_id')],
 'product': [('products','product_id'),('order_items','product_id')],
 'unique_customer': [('customers','customer_unique_id')],
 'seller': [('order_items','seller_id')],
}

def token(v):
    n=canonical(v,'uint')
    return ('int',n) if n is not None else ('raw',str(v))

def normalize(data):
    out={t:df.copy(deep=True) for t,df in data.items()}; audit={}; maps={}
    for t,schema in SCHEMA.items():
        if set(out[t])!=set(schema): raise ValueError(f'{t}: unexpected schema')
        out[t]=out[t][list(schema)]
    for group,cols in GROUPS.items():
        used=set(); raw=set()
        for t,c in cols:
            for v in out[t][c].dropna():
                cl=classify(v,'uint')
                if cl not in ('compatible','lossless_conversion','identifier_remapping'): raise ValueError(f'{t}.{c}: {cl}: {v!r}')
                k=token(v)
                (used if k[0]=='int' else raw).add(k[1])
        mapping={}; next_id=1
        for v in sorted(raw):
            while next_id in used: next_id+=1
            if next_id>4294967295: raise ValueError('ID range exhausted')
            mapping[v]=next_id; used.add(next_id)
        maps[group]=mapping
        for t,c in cols:
            s=out[t][c]; classes=Counter(classify(v,'uint') for v in s)
            out[t][c]=pd.array([None if pd.isna(v) else (token(v)[1] if token(v)[0]=='int' else mapping[token(v)[1]]) for v in s],dtype='UInt32')
            audit[f'{t}.{c}']=dict(classes)
    for t,schema in SCHEMA.items():
        for c,kind in schema.items():
            if kind=='uint': continue
            s=out[t][c]; classes=Counter(); vals=[]
            for v in s:
                cl=classify(v,kind); classes[cl]+=1
                if pd.isna(v): vals.append(None); continue
                if cl not in ('compatible','lossless_conversion','precision_adjustment'): raise ValueError(f'{t}.{c}: {cl}: {v!r}')
                if kind=='int': val=canonical(v,kind)
                elif kind=='money': val=Decimal(str(v)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
                elif kind=='date':
                    # Half-up to second, including exact half seconds.
                    ts=pd.Timestamp(v); floor=ts.floor('s'); val=floor+pd.Timedelta(seconds=int(ts-floor>=pd.Timedelta(milliseconds=500)))
                else: val=v
                if classify(val,kind) not in ('compatible','lossless_conversion'): raise ValueError(f'{t}.{c}: converted value invalid')
                vals.append(val)
            dtype={'int':'Int32','date':'datetime64[ns]'}.get(kind,'object')
            out[t][c]=pd.Series(vals,index=s.index,dtype=dtype)
            audit[f'{t}.{c}']=dict(classes)
        if len(out[t])!=len(data[t]): raise AssertionError('Row count changed')
        for c in schema:
            if not out[t][c].isna().equals(data[t][c].isna()): raise AssertionError(f'NULL mask changed: {t}.{c}')
    return out,audit,maps

def validate(data, allow_composite_duplicates=False):
    reports,_=evaluate(data,data)
    for t,r in reports.items():
        if r['null_pk_rows'] or (r['duplicate_pk_beyond_first'] and (not allow_composite_duplicates or len(PK[t])==1)):
            raise ValueError(f'{t}: key violation')
        if any(f['orphan_rows'] or f['null_rows'] for f in r['foreign_keys'].values()): raise ValueError(f'{t}: FK violation')
        if any(c['type_violations'] for c in r['columns'].values()): raise ValueError(f'{t}: datatype violation')
    return reports

def repair(data):
    out={t:df.copy(deep=True) for t,df in data.items()}; changes=[]
    validate(out,True)
    for t,c in [('order_items','order_item_id'),('order_payments','payment_sequential')]:
        df=out[t]; col=df.columns.get_loc(c)
        for order,positions in df.groupby('order_id',sort=False).indices.items():
            occupied={int(df.iat[p,col]) for p in positions}; seen=set(); next_id=1
            for p in positions:
                old=int(df.iat[p,col])
                if old not in seen: seen.add(old); continue
                while next_id in occupied: next_id+=1
                if next_id>2147483647: raise ValueError('Sequence range exhausted')
                df.iat[p,col]=next_id; occupied.add(next_id)
                changes.append({'table':t,'row_position':int(p),'order_id':int(order),'column':c,'old':old,'new':next_id})
        expected=int(data[t].duplicated(PK[t]).sum())
        if sum(x['table']==t for x in changes)!=expected: raise AssertionError('Not minimal')
        pd.testing.assert_frame_equal(df.drop(columns=c),data[t].drop(columns=c))
    validate(out)
    return out,changes
