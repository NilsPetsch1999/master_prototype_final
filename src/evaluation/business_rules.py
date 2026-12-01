"""Read-only diagnostic rules; not asserted to be universal Olist constraints."""
import pandas as pd
from decimal import Decimal, InvalidOperation
from .integrity import canonical
from .cross_table import views

def numeric(s):
    return pd.to_numeric(s,errors='coerce').replace([float('inf'),-float('inf')],float('nan'))

def dates(s):
    return pd.to_datetime(s,errors='coerce',utc=True)

def evaluate(data,keys,ref):
    out=[]
    def record(id,description,unit,eligible,passed,total=None):
        eligible=pd.Series(eligible).fillna(False).astype(bool).reset_index(drop=True)
        passed=pd.Series(passed).fillna(False).astype(bool).reset_index(drop=True)
        n=int(eligible.sum()); ok=int((eligible & passed).sum()); total=len(eligible) if total is None else total
        out.append(dict(rule_id=id,description=description,unit=unit,total=total,eligible=n,passed=ok,violations=n-ok,not_evaluable=total-n,violation_rate=(n-ok)/n if n else None))
    o=data['orders']; i=data['order_items']; p=data['products']; pay=data['order_payments']; c=data['customers']
    for id,a,b in [('BR01','order_purchase_timestamp','order_approved_at'),('BR02','order_purchase_timestamp','order_delivered_carrier_date'),('BR03','order_delivered_carrier_date','order_delivered_customer_date'),('BR04','order_purchase_timestamp','order_estimated_delivery_date')]:
        x,y=dates(o[a]),dates(o[b]); record(id,f'{b} >= {a}','order',x.notna()&y.notna(),y>=x)
    for id,df,col,unit in [('BR05',i,'price','item'),('BR06',i,'freight_value','item'),('BR07',pay,'payment_value','payment')]:
        x=numeric(df[col]); record(id,f'{col} >= 0',unit,x.notna(),x>=0)
    dims=p[['product_length_cm','product_height_cm','product_width_cm']].apply(numeric); record('BR08','All three product dimensions > 0','product',dims.notna().all(axis=1),(dims>0).all(axis=1))
    x=numeric(pay.payment_installments); record('BR09','Installments are nonnegative integers','payment',x.notna(),(x>=0)&(x%1==0))
    for id,t,col in [('BR10','order_items','order_item_id'),('BR11','order_payments','payment_sequential')]:
        d=pd.DataFrame({'key':keys[t]['order_id'],'seq':data[t][col].map(lambda v:canonical(v,'int'))}); eligible=[]; passed=[]
        parents=keys['orders']['order_id']; unique=set(parents[parents.notna()&~parents.duplicated(keep=False)])
        for k,g in d.dropna(subset=['key']).groupby('key',sort=False):
            eligible.append(k in unique and g.seq.notna().all()); passed.append(g.seq.notna().all() and sorted(g.seq.tolist())==list(range(1,len(g)+1)))
        record(id,'Sequence is exactly 1..n within observed child group','order_with_child_group',eligible,passed)
    agg,_=views(data,keys); a=agg['order_totals']; x=numeric(a.item_total); y=numeric(a.payment_value)
    record('BR12','Absolute order cost/payment difference <= 0.01 BRL','order',x.notna()&y.notna(),(x-y).abs()<=0.0100000001,total=len(o))
    delivered=o.order_status.eq('delivered').fillna(False); record('BR13','Delivered order has parseable delivery timestamp','delivered_order',delivered[delivered],dates(o.loc[delivered,'order_delivered_customer_date']).notna())
    cols=['customer_zip_code_prefix','customer_city','customer_state']; known=set(ref['customers'][cols].dropna().itertuples(index=False,name=None)); complete=c[cols].notna().all(axis=1)
    record('BR14','Complete location tuple observed in reference subset (novelty, not geographic validity)','customer',complete,[t in known for t in c[cols].itertuples(index=False,name=None)])
    return out
