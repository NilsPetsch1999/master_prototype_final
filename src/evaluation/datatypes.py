"""Read-only classifications; no schema conversion is performed."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from numbers import Integral
import pandas as pd

CATEGORIES = ('compatible','lossless_conversion','precision_adjustment','identifier_remapping','out_of_range','invalid_value','null_allowed','null_constraint_violation')

def classify(v, kind, required=False):
    if pd.isna(v):
        return 'null_constraint_violation' if required else 'null_allowed'
    if kind in ('int','uint','money'):
        try:
            d=Decimal(str(v))
        except (InvalidOperation,ValueError):
            return 'identifier_remapping' if kind=='uint' and isinstance(v,str) and v.strip() else 'invalid_value'
        if not d.is_finite(): return 'invalid_value'
        if kind=='money':
            if abs(d)>Decimal('9999999999.99'): return 'out_of_range'
            if d!=d.quantize(Decimal('.01')): return 'precision_adjustment'
            return 'lossless_conversion' if isinstance(v,str) else 'compatible'
        lo,hi=(0,4294967295) if kind=='uint' else (-2147483648,2147483647)
        if not lo<=d<=hi: return 'out_of_range'
        if d!=d.to_integral_value(): return 'invalid_value'
        return 'compatible' if isinstance(v,Integral) and not isinstance(v,bool) else 'lossless_conversion'
    if kind.startswith('str'):
        if not isinstance(v,str): return 'invalid_value'
        return 'compatible' if len(v)<=int(kind[3:]) else 'out_of_range'
    if kind=='date':
        try:
            if isinstance(v,(int,float)): return 'invalid_value'
            t=pd.Timestamp(v)
            if pd.isna(t) or t.tzinfo is not None: return 'invalid_value'
            if not 1000<=t.year<=9999: return 'out_of_range'
            if t.microsecond or t.nanosecond: return 'precision_adjustment'
            return 'lossless_conversion' if isinstance(v,str) else 'compatible'
        except (ValueError,TypeError,OverflowError): return 'invalid_value'
    return 'invalid_value'

def counts(series,kind,required):
    c=Counter(classify(v,kind,required) for v in series)
    return {k:c[k] for k in CATEGORIES}
