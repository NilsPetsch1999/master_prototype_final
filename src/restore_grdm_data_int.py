"""Decode native GRDM CSV output without repairing relational violations."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTEGER = {'product_name_lenght','product_description_lenght','product_photos_qty','product_weight_g','product_length_cm','product_height_cm','product_width_cm','payment_installments','order_item_id','payment_sequential'}
MONEY = {'price','freight_value','payment_value'}
IDS = {'customer_id','customer_unique_id','order_id','product_id','seller_id'}

def numbers(s):
    x = pd.to_numeric(s, errors='raise')
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite encoded values: {s.name}')
    return x

def integers(s):
    x = numbers(s)
    if not (x == x.round()).all():
        raise ValueError(f'Nonintegral encoded values: {s.name}')
    return x.astype('int64')

def decode(raw, codecs):
    restored, changes = {}, {}
    for t, spec in codecs.items():
        df = raw[t]
        out = pd.DataFrame(index=df.index)
        counts = {}
        pk = spec['primary_key']
        # GRDM keys are zero based; shift every occurrence consistently.
        keys = dict(spec['foreign_keys'])
        if len(pk) == 1:
            keys[pk[0]] = t
        for col, parent in keys.items():
            out[col] = integers(df[f'{parent}_id']) + 1
        expected = {f'{t}_id'} | {f'{p}_id' for p in keys.values()}
        for name, info in spec['attributes'].items():
            expected.add(name)
            col = info['original']
            x = numbers(df[name])
            if info['kind'] == 'categorical':
                x = integers(x)
                vals = dict(enumerate(info['values']))
                if info['missing_code'] is not None:
                    vals[info['missing_code']] = None
                if not x.isin(vals.keys()).all():
                    raise ValueError(f'Unknown category in {t}.{name}')
                out[col] = x.map(vals)
            else:
                missing = pd.Series(False, index=df.index)
                if 'missing_indicator' in info:
                    flag = info['missing_indicator']; expected.add(flag)
                    indicator = integers(df[flag])
                    if not indicator.isin([0,1]).all():
                        raise ValueError(f'Invalid missing flag: {t}.{flag}')
                    missing = indicator.eq(1)
                if info['kind'] == 'datetime':
                    rounded = x.round()
                    counts[col] = int(((x != rounded) & ~missing).sum())
                    out[col] = (pd.Timestamp(info['origin']) + pd.to_timedelta(rounded, unit='s')).mask(missing)
                elif info['kind'] == 'numeric':
                    rounded = x.round(0 if col in INTEGER else 2) if col in INTEGER | MONEY else x
                    counts[col] = int(((x != rounded) & ~missing).sum())
                    out[col] = rounded.mask(missing)
                else:
                    raise ValueError(f'Unknown codec: {info}')
        if set(df.columns) != expected:
            raise ValueError(f'Unexpected columns in {t}: {set(df.columns)^expected}')
        for col in out:
            if col in INTEGER | IDS:
                out[col] = out[col].astype('Int64')
        restored[t] = out[spec['original_columns']]
        changes[t] = counts
    return restored, changes

def evaluate(frames, codecs):
    report = {}
    for t, df in frames.items():
        spec = codecs[t]; pk = spec['primary_key']
        fks = {col: int((df[col].isna() | ~df[col].isin(frames[parent][codecs[parent]['primary_key'][0]])).sum()) for col,parent in spec['foreign_keys'].items()}
        report[t] = {'rows':len(df),'duplicate_pk_beyond_first':int(df.duplicated(pk).sum()),'rows_in_duplicate_pk_groups':int(df.duplicated(pk,keep=False).sum()),'null_pk_rows':int(df[pk].isna().any(axis=1).sum()),'invalid_fks':fks,'null_counts':{c:int(n) for c,n in df.isna().sum().items()},'distinct_counts':{c:int(n) for c,n in df.nunique().items()},'integer_range_violations':{c:int(((df[c]< (0 if c in IDS else -2147483648)) | (df[c]>(4294967295 if c in IDS else 2147483647))).sum()) for c in df if c in IDS|INTEGER}}
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--orders',type=int,default=1000); p.add_argument('--seed',type=int,default=42,help='Subset seed'); p.add_argument('--generation-seed',type=int,default=42); p.add_argument('--exp-name',default='pilot_1000_v1'); p.add_argument('--scale',default='1.0'); a=p.parse_args()
    tag=f'orders_{a.orders}_seed_{a.seed}'
    config=ROOT/'config/grdm_int'/tag
    native=ROOT/'external/GRDM/rdbdiff_workspace'/f'olist_int_{tag}'/a.exp_name/f'seed_{a.generation_seed}'/f'synthetic_data_sampled_structure_size_multiplier_{a.scale}'/'synthetic_database'
    dest=ROOT/'results/grdm_int'/tag/f'{a.exp_name}_seed_{a.generation_seed}'
    if dest.exists(): raise FileExistsError(dest)
    codecs=json.loads((config/'encoding.json').read_text(encoding='utf-8'))
    raw={t:pd.read_csv(native/f'{t}_synthetic.csv') for t in codecs}
    frames,changes=decode(raw,codecs)
    report=evaluate(frames,codecs)
    refs={t:pd.read_parquet(ROOT/'data/prepared_int'/tag/f'{t}.parquet') for t in codecs}
    for t, r in report.items():
        r['reference_rows']=len(refs[t]); r['row_difference']=r['rows']-len(refs[t]); r['rounding_changed_values']=changes[t]
        r['reference_null_counts']={c:int(n) for c,n in refs[t].isna().sum().items()}
    pairs=frames['order_items'][['order_id','product_id']]
    result={'experiment':a.exp_name,'subset_seed':a.seed,'generation_seed':a.generation_seed,'native_path':str(native),'tables':report,'total_rows':sum(len(d) for d in frames.values()),'integrity_valid':all(not r['duplicate_pk_beyond_first'] and not r['null_pk_rows'] and not any(r['invalid_fks'].values()) for r in report.values()),'repeated_order_product_pairs':{'duplicate_rows_beyond_first':int(pairs.duplicated().sum()),'rows_in_repeated_pairs':int(pairs.duplicated(keep=False).sum())},'external_repairs_applied':False,'key_translation':'native keys + 1; nonkey categorical identifiers decoded from original categories'}
    (dest/'raw').mkdir(parents=True); (dest/'restored').mkdir()
    for t,df in frames.items():
        shutil.copy2(native/f'{t}_synthetic.csv',dest/'raw'/f'{t}_synthetic.csv')
        df.to_parquet(dest/'restored'/f'{t}.parquet',index=False)
    (dest/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2)); print('Output:',dest)
if __name__=='__main__': main()
