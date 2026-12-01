from pathlib import Path
import os
import zipfile
import argparse
import pandas as pd
from sqlalchemy import create_engine, URL, text
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
TABLES = ['customers', 'orders', 'products', 'order_items', 'order_payments']
KEYS = {'customers':['customer_id'], 'orders':['order_id'], 'products':['product_id'], 'order_items':['order_id','order_item_id'], 'order_payments':['order_id','payment_sequential']}
FKS = [('orders','customer_id','customers'),('order_items','order_id','orders'),('order_items','product_id','products'),('order_payments','order_id','orders')]

def read_data(path):
    with zipfile.ZipFile(path) as z:
        return {t: pd.read_csv(z.open(f'olist_{t}_dataset.csv'), dtype=str, keep_default_na=False).replace('', None) for t in TABLES}

def main():
    p=argparse.ArgumentParser(); p.add_argument('archive', type=Path); p.add_argument('--check-only', action='store_true'); args=p.parse_args()
    data=read_data(args.archive)
    report={}
    for t,d in data.items():
        report[t]={'rows':len(d),'missing':d.isna().sum().to_dict(),'duplicate_keys':int(d.duplicated(KEYS[t]).sum()),'null_keys':int(d[KEYS[t]].isna().any(axis=1).sum())}
    for child,key,parent in FKS:
        report[child][f'invalid_{key}']=int((~data[child][key].isin(data[parent][key]) | data[child][key].isna()).sum())
    import json
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/'reference_profile.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if args.check_only: return
    load_dotenv(ROOT/'.env')
    engine=create_engine(URL.create('mysql+pymysql',username='root',password=os.environ['MYSQL_ROOT_PASSWORD'],host='127.0.0.1',port=int(os.getenv('MYSQL_PORT','3307')),database='olist_reference'))
    with engine.begin() as conn:
        for t in TABLES:
            if conn.execute(text(f'SELECT COUNT(*) FROM `{t}`')).scalar_one():
                raise RuntimeError('Reference tables must be empty; import cancelled.')
        for t,d in data.items():
            d.to_sql(t,conn,if_exists='append',index=False,chunksize=1000,method='multi')
            assert conn.execute(text(f'SELECT COUNT(*) FROM `{t}`')).scalar_one()==len(d)
    print('Import completed.')

if __name__=='__main__': main()
