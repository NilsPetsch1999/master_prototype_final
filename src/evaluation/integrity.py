import pandas as pd
from .datatypes import counts
from decimal import Decimal, InvalidOperation

SCHEMA = {
 'customers': {'customer_id':'uint','customer_unique_id':'uint','customer_zip_code_prefix':'str5','customer_city':'str255','customer_state':'str2'},
 'orders': {'order_id':'uint','customer_id':'uint','order_status':'str32','order_purchase_timestamp':'date','order_approved_at':'date','order_delivered_carrier_date':'date','order_delivered_customer_date':'date','order_estimated_delivery_date':'date'},
 'products': {'product_id':'uint','product_category_name':'str255', **{c:'int' for c in ['product_name_lenght','product_description_lenght','product_photos_qty','product_weight_g','product_length_cm','product_height_cm','product_width_cm']}},
 'order_items': {'order_id':'uint','order_item_id':'int','product_id':'uint','seller_id':'uint','shipping_limit_date':'date','price':'money','freight_value':'money'},
 'order_payments': {'order_id':'uint','payment_sequential':'int','payment_type':'str32','payment_installments':'int','payment_value':'money'}
}
PK={'customers':['customer_id'],'orders':['order_id'],'products':['product_id'],'order_items':['order_id','order_item_id'],'order_payments':['order_id','payment_sequential']}
FK=[('orders','customer_id','customers'),('order_items','order_id','orders'),('order_items','product_id','products'),('order_payments','order_id','orders')]

def canonical(v, kind):
    if pd.isna(v): return None
    if kind in ('int','uint'):
        try:
            d=Decimal(str(v)); lo,hi=(0,4294967295) if kind=='uint' else (-2147483648,2147483647)
            if d.is_finite() and lo<=d<=hi and d==d.to_integral_value(): return int(d)
        except (InvalidOperation,ValueError,OverflowError): pass
        return None
    return v

def valid(v,kind):
    if pd.isna(v): return True
    if kind in ('int','uint'): return canonical(v,kind) is not None
    if kind.startswith('str'): return isinstance(v,str) and len(v)<=int(kind[3:])
    if kind=='money':
        try:
            d=Decimal(str(v)); return d.is_finite() and abs(d)<=Decimal('9999999999.99') and d==d.quantize(Decimal('.01'))
        except (InvalidOperation,ValueError): return False
    if kind=='date':
        try:
            t=pd.Timestamp(v); return t.tzinfo is None and t.microsecond==0 and t.nanosecond==0
        except (ValueError,TypeError,OverflowError): return False
    return False

def evaluate(data,ref,required_columns=()):
    reports={}; keys={}; logical={}
    for t,schema in SCHEMA.items():
        df=data[t]; missing=sorted(set(schema)-set(df)); extra=sorted(set(df)-set(schema))
        if missing: raise ValueError(f'{t}: missing columns {missing}')
        # Numeric strings may be compared as integer values if representable. Invalid IDs remain distinct raw tokens, not silently coerced to NULL.
        k=pd.DataFrame(index=df.index)
        for c in set(PK[t]+[c for child,c,parent in FK if child==t]):
            def token(v):
                if pd.isna(v): return None
                n=canonical(v,schema[c]); return ('int',n) if n is not None else ('raw',str(v))
            k[c]=df[c].map(token)
        keys[t]=k
        pk=PK[t]; null=k[pk].isna().any(axis=1); nonnull=k.loc[~null,pk]
        reports[t]={'rows':len(df),'reference_rows':len(ref[t]),'row_difference':len(df)-len(ref[t]),'extra_columns':extra,'null_pk_rows':int(null.sum()),'duplicate_pk_beyond_first':int(nonnull.duplicated().sum()),'rows_in_duplicate_pk_groups':int(nonnull.duplicated(keep=False).sum()),'columns':{c:{'dtype':str(df[c].dtype),'nulls':int(df[c].isna().sum()),'distinct_nonnull':int(df[c].nunique()),'type_violations':int(sum(not valid(v,kind) for v in df[c])), 'datatype_classification':counts(df[c],kind,c in PK[t] or (t,c) in required_columns)} for c,kind in schema.items()},'foreign_keys':{}}
    for child,col,parent in FK:
        s=keys[child][col]; p=set(keys[parent][PK[parent][0]].dropna()); null=s.isna(); invalid=~s.isin(p)&~null
        reports[child]['foreign_keys'][col]={'parent':parent,'orphan_rows':int(invalid.sum()),'null_rows':int(null.sum())}
    return reports,keys
