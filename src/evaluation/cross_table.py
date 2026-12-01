"""Cross-table comparisons with canonical keys and validated many-to-one joins."""
import pandas as pd
from .correlations import pair,conditional,num

def views(data,keys):
    audit={}
    def table(t,cols):
        d=data[t][cols].copy().reset_index(drop=True)
        for c in keys[t]: d['_'+c]=keys[t][c].reset_index(drop=True)
        return d
    def join(a,b,key,label):
        right=b[b[key].notna()]; left=a[a[key].notna()]; dup=right[key].duplicated(keep=False)
        bad=set(right.loc[dup,key]); ambiguous=left[key].isin(bad)
        clean=right[~dup]; out=left[~ambiguous].merge(clean,on=key,how='inner',validate='many_to_one')
        audit[label]=dict(left_rows=len(a),matched_rows=len(out),null_left_keys=len(a)-len(left),ambiguous_left_rows=int(ambiguous.sum()),unmatched_nonnull_rows=len(left)-int(ambiguous.sum())-len(out),duplicate_parent_rows=int(dup.sum()))
        return out
    o=table('orders',['order_purchase_timestamp','order_delivered_customer_date','order_status']); c=table('customers',['customer_state']); p=table('products',['product_weight_g']); i=table('order_items',['price','freight_value']); pay=table('order_payments',['payment_value'])
    # Remove unrelated internal key columns to avoid merge suffix collisions.
    oc=join(o,c[['_customer_id','customer_state']],'_customer_id','orders_customers')
    oc['delivery_days']=(pd.to_datetime(oc.order_delivered_customer_date,errors='coerce',utc=True)-pd.to_datetime(oc.order_purchase_timestamp,errors='coerce',utc=True)).dt.total_seconds()/86400
    ip=join(i,p[['_product_id','product_weight_g']],'_product_id','items_products')
    ic=join(i,oc[['_order_id','customer_state','delivery_days']],'_order_id','items_orders_customers')
    i['item_total']=num(i.price)+num(i.freight_value); pay['payment_value']=num(pay.payment_value)
    def totals(d,col):
        g=d.dropna(subset=['_order_id']).groupby('_order_id',sort=False)[col]; s=g.sum(min_count=1); s[g.count()!=g.size()]=float('nan'); return s.reset_index()
    # Include only orders with both observed, complete child totals; no Cartesian join.
    agg=join(o[['_order_id']],totals(i,'item_total'),'_order_id','orders_item_totals')
    agg=join(agg,totals(pay,'payment_value'),'_order_id','orders_payment_totals')
    # An order with ambiguous parent identity cannot count twice.
    agg=agg[~agg['_order_id'].duplicated(keep=False)]
    audit['order_totals_final']={'matched_rows':len(agg),'orders_rows':len(o)}
    return {'orders_customers':oc,'items_products':ip,'items_customers':ic,'order_totals':agg},audit

def evaluate(data,keys,ref,refkeys):
    a,ra=views(ref,refkeys); b,rb=views(data,keys); pairs=[]; cond=[]
    for scope,x,y in [('items_products','product_weight_g','freight_value'),('items_products','product_weight_g','price'),('order_totals','item_total','payment_value')]:
        pairs.append(pair(a[scope],b[scope],x,y,'spearman',scope))
    for scope,g,v in [('orders_customers','customer_state','delivery_days'),('items_customers','customer_state','freight_value'),('orders_customers','order_status','delivery_days')]:
        cond+=conditional(a[scope],b[scope],g,v,'KS',scope)
    return pairs,cond,{'reference':ra,'candidate':rb}
