"""Scenario availability, not application test coverage."""
import pandas as pd
from .business_rules import numeric, dates
from .cross_table import views
from .integrity import canonical,PK

def evaluate(data,keys,ref,refkeys):
    def counts(d,k):
        out=[]
        def add(id,description,unit,mask,kind='ordinary'):
            mask=pd.Series(mask).fillna(False).astype(bool); n=int(mask.sum()); total=len(mask)
            out.append(dict(scenario_id=id,description=description,unit=unit,scenario_type=kind,count=n,denominator=total,rate=n/total if total else None,present=n>0))
        o=d['orders']; i=d['order_items']; p=d['products']; pay=d['order_payments']; c=d['customers']
        ids=k['orders']['order_id']; ids=ids[ids.notna()&~ids.duplicated(keep=False)]
        def groupcount(t): return k[t]['order_id'].dropna().value_counts()
        ni=ids.map(groupcount('order_items')).fillna(0); npay=ids.map(groupcount('order_payments')).fillna(0)
        add('TC01','Exactly one item','unique_order',ni==1); add('TC02','Multiple items','unique_order',ni>1); add('TC03','No items','unique_order',ni==0,'exception')
        add('TC04','Multiple payment rows','unique_order',npay>1)
        types=pd.DataFrame({'key':k['order_payments']['order_id'],'type':pay.payment_type}).dropna().groupby('key')['type'].nunique(); add('TC05','Multiple payment types','unique_order',ids.map(types).fillna(0)>1)
        pairs=k['order_items'][['order_id','product_id']].dropna(); repeated=set(pairs.loc[pairs.duplicated(keep=False),'order_id']); add('TC06','Repeated product within order','unique_order',ids.isin(repeated)); add('TC07','No payments','unique_order',npay==0,'exception')
        add('TC08','Cancelled order','order',o.order_status.eq('canceled'),'exception'); add('TC09','Unavailable order','order',o.order_status.eq('unavailable'),'exception')
        add('TC10','Delivered later than estimated timestamp','order',o.order_status.eq('delivered')&(dates(o.order_delivered_customer_date)>dates(o.order_estimated_delivery_date)),'exception')
        add('TC11','Product with missing nonkey attributes','product',p.drop(columns=['product_id']).isna().any(axis=1),'boundary')
        add('TC12','Order with missing timestamp','order',o.filter(regex='timestamp|_at$|_date$').isna().any(axis=1),'boundary')
        add('TC13','Zero freight','item',numeric(i.freight_value)==0,'boundary')
        a,_=views(d,k); totals=a['order_totals']; r,_=views(ref,refkeys); threshold=numeric(r['order_totals'].item_total).quantile(.95)
        add('TC14',f'Order cost >= reference 95th percentile ({threshold:.2f} BRL; orders with both child totals)','order_with_both_totals',numeric(totals.item_total)>=threshold,'boundary')
        add('TC15','Payment with multiple installments','payment',numeric(pay.payment_installments)>1)
        # Count distinct orders per logical customer, not number of customer rows.
        cc=pd.DataFrame({'customer':k['customers']['customer_id'],'logical':c.customer_unique_id.map(lambda v:canonical(v,'uint'))}).dropna(); cc=cc[~cc.customer.duplicated(keep=False)]
        oo=pd.DataFrame({'order':k['orders']['order_id'],'customer':k['orders']['customer_id']}).dropna(); oo=oo[~oo.order.duplicated(keep=False)]; joined=oo.merge(cc,on='customer',validate='many_to_one'); groups=joined.groupby('logical')['order'].nunique()
        add('TC16','Logical customer with multiple distinct orders','logical_customer_with_order',groups>1)
        delta=(numeric(totals.item_total)-numeric(totals.payment_value)).abs(); add('TC17','Order cost/payment difference > 0.01 BRL','order_with_both_totals',delta[delta.notna()]>0.0100000001,'exception')
        for t,suffix in [('order_items','a'),('order_payments','b')]:
            pk=k[t][PK[t]]; add('TC18'+suffix,'Row participating in duplicate composite PK',t,pk.notna().all(axis=1)&pk.duplicated(keep=False),'negative_integrity')
        return out
    a=counts(ref,refkeys); b=counts(data,keys); result=[]
    for r,c in zip(a,b):
        result.append(dict(**c,reference_count=r['count'],reference_denominator=r['denominator'],reference_rate=r['rate'],reference_present=r['present'],absolute_rate_difference=abs(c['rate']-r['rate']) if c['rate'] is not None and r['rate'] is not None else None))
    return result
