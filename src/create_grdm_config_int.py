import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ['customers','products','orders','order_items','order_payments']
PK = {'customers':['customer_id'],'products':['product_id'],'orders':['order_id'],'order_items':['order_id','order_item_id'],'order_payments':['order_id','payment_sequential']}
FK = {'customers':{},'products':{},'orders':{'customer_id':'customers'},'order_items':{'order_id':'orders','product_id':'products'},'order_payments':{'order_id':'orders'}}
CAT = {'customer_unique_id','seller_id','customer_zip_code_prefix','customer_city','customer_state','order_status','product_category_name','payment_type','order_item_id','payment_sequential'}
DATES = {'order_purchase_timestamp','order_approved_at','order_delivered_carrier_date','order_delivered_customer_date','order_estimated_delivery_date','shipping_limit_date'}

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--orders',type=int,default=1000); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    tag=f'orders_{a.orders}_seed_{a.seed}'
    source=ROOT/'data/prepared_int'/tag
    out=ROOT/'config/grdm_int'/tag
    if out.exists(): raise FileExistsError(out)
    frames={t:pd.read_parquet(source/f'{t}.parquet').sort_values(PK[t]).reset_index(drop=True) for t in TABLES}
    for t,df in frames.items():
        if df.empty or df[PK[t]].isna().any().any() or df.duplicated(PK[t]).any(): raise ValueError(f'Invalid PK or empty table: {t}')
    if len(frames['orders'])!=a.orders: raise ValueError('Unexpected order count')
    maps={t:pd.Series(np.arange(len(frames[t])),index=frames[t][PK[t][0]]) for t in ['customers','products','orders']}
    meta={'relation_order':[[None,'customers'],[None,'products'],['customers','orders'],['orders','order_items'],['products','order_items'],['orders','order_payments']], 'tables':{t:{'parents':list(FK[t].values()),'children':[c for c in TABLES if t in FK[c].values()]} for t in TABLES}}
    encoded={}; domains={}; codecs={}; report={}
    for t,df in frames.items():
        result=pd.DataFrame({f'{t}_id':np.arange(len(df),dtype=np.int64)})
        domain={}; codec={}; skip=set(FK[t]);
        if len(PK[t])==1: skip.add(PK[t][0])
        for col,parent in FK[t].items():
            v=df[col].map(maps[parent]);
            if v.isna().any(): raise ValueError(f'Invalid FK {t}.{col}')
            result[f'{parent}_id']=v.astype('int64')
        for col in df.columns:
            if col in skip: continue
            s=df[col]; name=col[:-3]+'_code' if col.endswith('_id') else col
            info={'original':col,'dtype':str(s.dtype),'null_count':int(s.isna().sum())}
            if col in CAT:
                # Missing category is represented by a separate code, not a text sentinel.
                vals=sorted(s.dropna().unique().tolist()); vals=[v.item() if isinstance(v,np.generic) else v for v in vals]
                codes=s.map({v:i for i,v in enumerate(vals)}); missing=len(vals) if s.isna().any() else None
                if missing is not None: codes=codes.fillna(missing)
                result[name]=codes.astype('int64'); domain[name]={'type':'discrete','size':len(vals)+int(missing is not None)}
                info.update(kind='categorical',values=vals,missing_code=missing)
            else:
                if col in DATES:
                    dt=pd.to_datetime(s,errors='raise'); origin=dt.min() if dt.notna().any() else pd.Timestamp('1970-01-01'); v=(dt-origin).dt.total_seconds(); info.update(kind='datetime',origin=origin.isoformat())
                else:
                    v=pd.to_numeric(s,errors='raise').astype(float); info.update(kind='numeric')
                if not np.isfinite(v.dropna()).all(): raise ValueError(f'Nonfinite {t}.{col}')
                if v.isna().any():
                    indicator=name+'_missing'; result[indicator]=v.isna().astype('int64'); domain[indicator]={'type':'discrete','size':int(result[indicator].nunique())};
                    if domain[indicator]['size']==1: raise ValueError(f'All-null column {t}.{col}: explicit handling required')
                    info['missing_indicator']=indicator
                fill=float(v.median()) if v.notna().any() else 0.; result[name]=v.fillna(fill).astype(float); info['fill_value']=fill
                domain[name]={'type':'continuous','size':int(result[name].nunique())}
            codec[name]=info
        assert not result.isna().any().any() and np.isfinite(result.to_numpy(dtype=float)).all()
        encoded[t]=result; domains[t]=domain; codecs[t]={'original_columns':list(df.columns),'attributes':codec,'primary_key':PK[t],'foreign_keys':FK[t]}
        report[t]={'rows':len(df),'encoded_columns':len(result.columns),'original_nulls':{c:int(n) for c,n in df.isna().sum().items() if n}}
    pairs=frames['order_items'][['order_id','product_id']]
    report['repeated_order_product_pairs']={'duplicate_rows_beyond_first':int(pairs.duplicated().sum()),'rows_in_repeated_pairs':int(pairs.duplicated(keep=False).sum())}
    data=out/'training_data'; data.mkdir(parents=True)
    for t in TABLES:
        encoded[t].to_csv(data/f'{t}.csv',index=False); dump(data/f'{t}_domain.json',domains[t])
    dump(data/'dataset_meta.json',meta); dump(out/'encoding.json',codecs); dump(out/'preparation_report.json',report)
    config={'data':{'dataset_name':f'olist_int_{tag}','data_path':str(data),'dimension_tables':[]},'model':{'gnn_aggr':'sum','d_layers':[512,1024,512],'dropout':0.0,'dim_t':128},'diffusion':{'num_timesteps':500,'gaussian_loss_type':'mse','scheduler':'cosine'},'trainer':{'lr':6e-4,'weight_decay':1e-5,'steps':5000},'sampler':{'sample_batch_size':1024,'size_multiplier':1.0}}
    dump(out/'config.json',config); print(json.dumps(report,indent=2)); print('Config:',out/'config.json')
if __name__=='__main__': main()
