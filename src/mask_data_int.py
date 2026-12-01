"""Mask a prepared Olist integer subset; no database writes or external repairs."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
import pandas as pd
from dotenv import load_dotenv

TABLES = ['customers', 'orders', 'products', 'order_items', 'order_payments']
PK = {'customers':['customer_id'], 'orders':['order_id'], 'products':['product_id'], 'order_items':['order_id','order_item_id'], 'order_payments':['order_id','payment_sequential']}
FK = [('orders','customer_id','customers','customer_id'), ('order_items','order_id','orders','order_id'), ('order_items','product_id','products','product_id'), ('order_payments','order_id','orders','order_id')]
LOCATION = ['customer_zip_code_prefix','customer_city','customer_state']
CHANGED = {'customers':['customer_id','customer_unique_id',*LOCATION], 'orders':['customer_id']}

def validate(frames):
    result = {}
    for t, df in frames.items():
        result[t] = {'rows':len(df), 'duplicate_pk_beyond_first':int(df.duplicated(PK[t]).sum()), 'null_pk_rows':int(df[PK[t]].isna().any(axis=1).sum()), 'invalid_fks':{}}
    for child, col, parent, pcol in FK:
        result[child]['invalid_fks'][col] = int((~frames[child][col].isin(frames[parent][pcol]) | frames[child][col].isna()).sum())
    valid = all(not r['duplicate_pk_beyond_first'] and not r['null_pk_rows'] and not any(r['invalid_fks'].values()) for r in result.values())
    return result, valid

def make_mapping(root, group, secret, seed, offset):
    ids = pd.read_parquet(root/'data'/'mappings'/f'{group}.parquet', columns=['integer_id'])['integer_id']
    ids = sorted(int(v) for v in ids)
    if ids != list(range(1,len(ids)+1)) or not ids or max(ids)>=offset or offset+len(ids)>4294967295:
        raise ValueError(f'Unexpected full reference mapping: {group}')
    ordered = sorted(ids, key=lambda i: (hmac.digest(secret, f'olist-int-v1:{seed}:{group}:{i}'.encode(), 'sha256'),i))
    return {original:offset+j for j,original in enumerate(ordered,1)}

def mask(frames, maps, seed):
    out = {t:df.copy(deep=True) for t,df in frames.items()}
    for t,col,group in [('customers','customer_id','customer'),('orders','customer_id','customer'),('customers','customer_unique_id','unique_customer')]:
        mapped = frames[t][col].map(maps[group])
        if mapped.isna().any(): raise ValueError(f'Missing mapping: {t}.{col}')
        out[t][col] = mapped.astype('UInt32')
    permutation = np.random.default_rng(seed).permutation(len(frames['customers']))
    for col in LOCATION:
        out['customers'][col] = frames['customers'][col].iloc[permutation].reset_index(drop=True)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orders', type=int, required=True)
    p.add_argument('--seed', type=int, default=42, help='Reference subset seed')
    p.add_argument('--masking-seed', type=int, default=42)
    root=Path(__file__).resolve().parent.parent
    p.add_argument('--root', type=Path, default=root)
    args=p.parse_args(); root=args.root.resolve()
    if args.orders<1 or min(args.seed,args.masking_seed)<0: p.error('Orders must be positive and seeds nonnegative')
    load_dotenv(root/'.env')
    secret=os.getenv('MASKING_SECRET')
    if not secret: raise RuntimeError('MASKING_SECRET missing from environment or .env; do not print or share it')
    start=perf_counter(); subset=f'orders_{args.orders}_seed_{args.seed}'
    source=root/'data'/'prepared_int'/subset
    frames={t:pd.read_parquet(source/f'{t}.parquet').sort_values(PK[t],kind='stable').reset_index(drop=True) for t in TABLES}
    if len(frames['orders'])!=args.orders: raise ValueError('Wrong reference subset size')
    ref_stats,valid=validate(frames)
    if not valid: raise ValueError('Invalid reference integrity')
    loaded=perf_counter()
    maps={g:make_mapping(root,g,secret.encode(),args.masking_seed,o) for g,o in [('customer',1000000),('unique_customer',2000000)]}
    mapped=perf_counter(); out=mask(frames,maps,args.masking_seed); masked=perf_counter()
    stats,valid=validate(out)
    if not valid: raise ValueError('Masked integrity failed')
    for t in TABLES:
        unchanged=[c for c in frames[t] if c not in CHANGED.get(t,[])]
        pd.testing.assert_frame_equal(frames[t][unchanged],out[t][unchanged])
        if len(frames[t])!=len(out[t]): raise ValueError('Row count changed')
        stats[t]['reference_rows']=len(frames[t]); stats[t]['null_counts']={c:int(n) for c,n in out[t].isna().sum().items()}
    location_before=frames['customers'][LOCATION].value_counts(dropna=False).sort_index()
    location_after=out['customers'][LOCATION].value_counts(dropna=False).sort_index()
    pd.testing.assert_series_equal(location_before,location_after)
    ids_report={}
    for col,group in [('customer_id','customer'),('customer_unique_id','unique_customer')]:
        a=frames['customers'][col]; b=out['customers'][col]
        if a.nunique()!=b.nunique() or b.isna().any() or b.isin(maps[group].keys()).any(): raise ValueError(f'Invalid pseudonyms: {col}')
        ids_report[col]={'reference_distinct':int(a.nunique()),'masked_distinct':int(b.nunique()),'overlap_with_full_reference':int(b.isin(maps[group].keys()).sum()),'changed_rows':int((a!=b).sum())}
    location_changed=int(frames['customers'][LOCATION].ne(out['customers'][LOCATION]).any(axis=1).sum())
    checked=perf_counter()
    dest=root/'results'/'masked_int'/subset/f'mask_seed_{args.masking_seed}_{time_ns()}'
    target=dest/'restored'; target.mkdir(parents=True,exist_ok=False)
    for t,df in out.items(): df.to_parquet(target/f'{t}.parquet',index=False)
    written=perf_counter()
    report={'subset_seed':args.seed,'masking_seed':args.masking_seed,'reference_path':str(source),'tables':stats,'total_rows':sum(map(len,out.values())),'integrity_valid':valid,'unchanged_attributes_verified':True,'location_joint_distribution_preserved':True,'location_changed_rows':location_changed,'location_unchanged_rows':len(out['customers'])-location_changed,'identifiers':ids_report,'external_repairs_applied':False,'timing_seconds':{'load_and_reference_validation':loaded-start,'mapping_setup':mapped-loaded,'masking':masked-mapped,'validation':checked-masked,'parquet_write':written-checked,'total_excluding_report_write':written-start}}
    (dest/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Output:',dest)

if __name__=='__main__': main()
