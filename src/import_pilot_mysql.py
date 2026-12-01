"""Provision independent pilot schemas; verify all values before committing DML."""
import argparse
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pymysql
from dotenv import load_dotenv
from evaluation.integrity import SCHEMA, PK, FK, valid, canonical
from normalization.pipeline import validate

ROOT = Path(__file__).resolve().parents[1]
ORDER = ('customers', 'products', 'orders', 'order_items', 'order_payments')
METHODS = ('masked', 'hma', 'relsynth', 'argn', 'grdm')
DEFAULT_RUN = 'run_1795818338890137504'


def ident(s):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', s):
        raise ValueError(f'Unsafe SQL identifier: {s!r}')
    return '`' + s + '`'


def schema_statements(text):
    statements = [s.strip() for s in text.split(';') if s.strip()]
    if len(statements) != 7 or not re.fullmatch(
        r'CREATE DATABASE IF NOT EXISTS olist_reference_int\s+CHARACTER SET utf8mb4\s+COLLATE utf8mb4_bin', statements[0], re.I
    ) or not re.fullmatch(r'USE olist_reference_int', statements[1], re.I):
        raise ValueError('Unexpected schema header; inspect SQL file before proceeding')
    for t, sql in zip(ORDER, statements[2:]):
        if not re.match(r'CREATE TABLE IF NOT EXISTS '+t+r'\s*\(', sql, re.I):
            raise ValueError(f'Unexpected schema statement for {t}')
    return statements[2:]


def convert(v, kind):
    if pd.isna(v): return None
    if not valid(v, kind): raise ValueError(f'Unrepresentable {kind} value')
    if kind in ('int', 'uint'): return canonical(v, kind)
    if kind == 'money': return Decimal(str(v)).quantize(Decimal('.01'))
    if kind == 'date': return pd.Timestamp(v).to_pydatetime()
    return v


def load_rows(path):
    frames = {t: pd.read_parquet(path / f'{t}.parquet') for t in ORDER}
    for t, df in frames.items():
        if set(df.columns) != set(SCHEMA[t]): raise ValueError(f'{t}: schema mismatch')
    validate(frames)
    rows = {}
    for t in ORDER:
        schema = SCHEMA[t]
        rows[t] = [tuple(convert(v, k) for v, k in zip(row, schema.values()))
                   for row in frames[t][list(schema)].itertuples(index=False, name=None)]
    return rows


def session(cur):
    cur.execute('SELECT VERSION(), @@SESSION.sql_mode, @@SESSION.foreign_key_checks, @@SESSION.unique_checks')
    version, mode, fk, unique = cur.fetchone()
    if not ({'STRICT_TRANS_TABLES', 'STRICT_ALL_TABLES'} & set(mode.split(','))) or fk != 1 or unique != 1:
        raise RuntimeError('Strict mode, FK checks and unique checks must be enabled')
    return dict(version=version, sql_mode=mode, foreign_key_checks=fk, unique_checks=unique)


def signature(cur, db):
    queries = {
      'tables': 'SELECT TABLE_NAME, ENGINE, TABLE_COLLATION FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s ORDER BY TABLE_NAME',
      'columns': 'SELECT TABLE_NAME, COLUMN_NAME, ORDINAL_POSITION, COLUMN_TYPE, IS_NULLABLE, COLUMN_DEFAULT, EXTRA, CHARACTER_SET_NAME, COLLATION_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s ORDER BY TABLE_NAME, ORDINAL_POSITION',
      'keys': 'SELECT TABLE_NAME, CONSTRAINT_NAME, COLUMN_NAME, ORDINAL_POSITION, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME FROM information_schema.KEY_COLUMN_USAGE WHERE TABLE_SCHEMA=%s ORDER BY TABLE_NAME, CONSTRAINT_NAME, ORDINAL_POSITION',
      'foreign_key_actions': 'SELECT TABLE_NAME, CONSTRAINT_NAME, UPDATE_RULE, DELETE_RULE FROM information_schema.REFERENTIAL_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=%s ORDER BY TABLE_NAME, CONSTRAINT_NAME',
    }
    out = {}
    for key, sql in queries.items():
        cur.execute(sql, (db,)); out[key] = cur.fetchall()
    return out


def readback(cur, rows):
    report = {}
    for t in ORDER:
        cols = list(SCHEMA[t]); pk = [cols.index(c) for c in PK[t]]
        cur.execute('SELECT '+','.join(map(ident, cols))+' FROM '+ident(t))
        actual = cur.fetchall()
        expected = {tuple(r[i] for i in pk): r for r in rows[t]}
        stored = {tuple(r[i] for i in pk): r for r in actual}
        if len(expected) != len(rows[t]) or len(stored) != len(actual):
            raise AssertionError(f'{t}: duplicate keys')
        missing = expected.keys() - stored.keys(); extra = stored.keys() - expected.keys()
        mismatch = sum(expected[k] != stored[k] for k in expected.keys() & stored.keys())
        report[t] = dict(expected_rows=len(rows[t]), stored_rows=len(actual), missing_keys=len(missing), extra_keys=len(extra), mismatched_rows=mismatch)
        if missing or extra or mismatch or len(actual) != len(rows[t]):
            raise AssertionError(f'{t}: read-back mismatch {report[t]}')
    return report


def scalar(cur, sql):
    cur.execute(sql); return int(cur.fetchone()[0])


def diagnostics(cur):
    out = {'row_counts': {}, 'primary_key_duplicates': {}, 'foreign_keys': {}}
    for t in ORDER:
        table = ident(t); keys = ','.join(map(ident, PK[t]))
        out['row_counts'][t] = scalar(cur, f'SELECT COUNT(*) FROM {table}')
        out['primary_key_duplicates'][t] = scalar(cur, f'SELECT COALESCE(SUM(n-1),0) FROM (SELECT COUNT(*) n FROM {table} GROUP BY {keys} HAVING COUNT(*)>1) d')
    for child, col, parent in FK:
        c, p, k, pk = map(ident, (child, parent, col, PK[parent][0]))
        orphan = scalar(cur, f'SELECT COUNT(*) FROM {c} c LEFT JOIN {p} p ON c.{k}=p.{pk} WHERE c.{k} IS NOT NULL AND p.{pk} IS NULL')
        null = scalar(cur, f'SELECT COUNT(*) FROM {c} WHERE {k} IS NULL')
        out['foreign_keys'][child+'.'+col] = dict(orphan_rows=orphan, null_rows=null)
        if orphan or null: raise AssertionError('FK data quality violation')
    if any(out['primary_key_duplicates'].values()): raise AssertionError('PK violation')
    # Diagnostic SQL queries, not assertions of business validity.
    out['sql_scenarios'] = {
        'orders_without_items': scalar(cur, 'SELECT COUNT(*) FROM orders o WHERE NOT EXISTS (SELECT 1 FROM order_items i WHERE i.order_id=o.order_id)'),
        'orders_without_payments': scalar(cur, 'SELECT COUNT(*) FROM orders o WHERE NOT EXISTS (SELECT 1 FROM order_payments p WHERE p.order_id=o.order_id)'),
        'orders_with_multiple_items': scalar(cur, 'SELECT COUNT(*) FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(*)>1) x'),
        'orders_with_repeated_products': scalar(cur, 'SELECT COUNT(DISTINCT order_id) FROM (SELECT order_id,product_id FROM order_items GROUP BY order_id,product_id HAVING COUNT(*)>1) x'),
        'financial_evaluable_orders': scalar(cur, 'SELECT COUNT(*) FROM (SELECT order_id,SUM(price+freight_value) total FROM order_items GROUP BY order_id HAVING COUNT(*)=COUNT(price+freight_value)) i JOIN (SELECT order_id,SUM(payment_value) total FROM order_payments GROUP BY order_id HAVING COUNT(*)=COUNT(payment_value)) p USING(order_id)'),
        'financial_discrepancies': scalar(cur, 'SELECT COUNT(*) FROM (SELECT order_id,SUM(price+freight_value) total FROM order_items GROUP BY order_id HAVING COUNT(*)=COUNT(price+freight_value)) i JOIN (SELECT order_id,SUM(payment_value) total FROM order_payments GROUP BY order_id HAVING COUNT(*)=COUNT(payment_value)) p USING(order_id) WHERE ABS(i.total-p.total)>0.01'),
    }
    return out


def constraint_probes(cur, rows):
    if not rows['customers'] or not rows['orders']: return {'status': 'not_evaluable_empty_table'}
    ids = {r[0] for r in rows['customers']}; absent = 0
    while absent in ids: absent += 1
    if absent > 4294967295: raise ValueError('No unused customer ID for probe')
    tests = [
        ('duplicate_pk', 'INSERT INTO customers (customer_id) VALUES (%s)', (rows['customers'][0][0],), 1062),
        ('orphan_fk', 'UPDATE orders SET customer_id=%s WHERE order_id=%s', (absent, rows['orders'][0][0]), 1452),
        ('null_pk', 'INSERT INTO customers (customer_id) VALUES (NULL)', (), 1048),
    ]
    out = {}
    for name, sql, args, code in tests:
        cur.execute('SAVEPOINT probe')
        try:
            cur.execute(sql, args)
        except pymysql.MySQLError as e:
            if e.args[0] != code: raise
            out[name] = {'rejected': True, 'mysql_error_code': code}
        else:
            raise AssertionError(f'{name}: invalid operation accepted')
        finally:
            cur.execute('ROLLBACK TO SAVEPOINT probe')
            cur.execute('RELEASE SAVEPOINT probe')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orders', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--postprocess-run', default=DEFAULT_RUN)
    p.add_argument('--prefix', default='olist_pilot')
    p.add_argument('--batch-size', type=int, default=1000)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--methods', nargs='+',
                   choices=METHODS, default=list(METHODS))
    p.add_argument('--skip-reference', action='store_true')
    a = p.parse_args()
    if len(a.methods) != len(set(a.methods)):
        p.error('Duplicate methods are not allowed')
    if a.batch_size < 1 or a.orders < 1 or not re.fullmatch(r'run_\d+', a.postprocess_run): p.error('Invalid arguments')
    if (a.orders, a.seed) != (1000,42) and a.postprocess_run == DEFAULT_RUN: p.error('Supply the explicit postprocessing run')
    subset = f'orders_{a.orders}_seed_{a.seed}'
    base = ROOT/'results'/'postprocessing_int'/subset/a.postprocess_run
    paths = {}
    if not a.skip_reference:
        paths['reference'] = ROOT/'data'/'prepared_int'/subset
    paths.update({m:base/m/'repaired' for m in a.methods})
    dbs = {m:a.prefix+'_'+m for m in paths}
    for db in dbs.values():
        ident(db)
        if db in ('olist_reference_int','olist_reference','olist_masked_int','olist_masked','olist_synthetic'): p.error('Reserved database name')
    ddl = schema_statements((ROOT/'sql'/'03_create_integer_schema.sql').read_text(encoding='utf-8-sig'))
    load_dotenv(ROOT/'.env')
    conn = pymysql.connect(host='127.0.0.1', port=int(os.getenv('MYSQL_PORT','3308')), user='root', password=os.environ['MYSQL_ROOT_PASSWORD'], charset='utf8mb4', autocommit=False, connect_timeout=5)
    out = ROOT/'results'/'mysql_validation'/subset/f'run_{time.time_ns()}'
    out.mkdir(parents=True, exist_ok=False)
    report = {'status':'preflight', 'check_only':a.check_only, 'postprocess_run':a.postprocess_run, 'methods':list(a.methods), 'skip_reference':a.skip_reference, 'datasets':{}}
    def save(): (out/'report.json').write_text(json.dumps(report, indent=2, default=str),encoding='utf-8')
    try:
        with conn.cursor() as cur:
            report['session'] = session(cur)
            cur.execute('SELECT SCHEMA_NAME FROM information_schema.SCHEMATA'); existing = {r[0].lower() for r in cur.fetchall()}
            if any(db.lower() in existing for db in dbs.values()): raise RuntimeError('Target database already exists. No overwrite; select a new --prefix.')
            baseline = signature(cur, 'olist_reference_int')
            if {r[0] for r in baseline['tables']} != set(ORDER) or any(r[1] != 'InnoDB' for r in baseline['tables']): raise RuntimeError('Unexpected live reference schema or engine')
            # Validate all files before creating any database.
            for m, path in paths.items():
                t0 = time.perf_counter(); rows = load_rows(path)
                report['datasets'][m] = {'source':str(path),'database':dbs[m],'status':'preflight_passed','rows':sum(map(len,rows.values())),'preflight_seconds':time.perf_counter()-t0}
                print(m, 'preflight:', report['datasets'][m]['rows'], 'rows', flush=True)
            del rows
            if a.check_only:
                report['status']='check_only_passed'; save(); return
            for m, path in paths.items():
                r=report['datasets'][m]; db=dbs[m]; r['status']='creating_schema'; save()
                t0=time.perf_counter()
                cur.execute('CREATE DATABASE '+ident(db)+' CHARACTER SET utf8mb4 COLLATE utf8mb4_bin')
                cur.execute('USE '+ident(db))
                for stmt in ddl: cur.execute(stmt)
                if signature(cur,db)!=baseline: raise AssertionError('Target schema differs from live reference')
                r['schema_seconds']=time.perf_counter()-t0
                rows=load_rows(path); session(cur)
                r['status']='inserting'; save(); t0=time.perf_counter()
                conn.begin()
                for t in ORDER:
                    cols=','.join(map(ident,SCHEMA[t])); placeholders=','.join(['%s']*len(SCHEMA[t]))
                    sql=f'INSERT INTO {ident(t)} ({cols}) VALUES ({placeholders})'
                    for i in range(0,len(rows[t]),a.batch_size):
                        cur.executemany(sql,rows[t][i:i+a.batch_size])
                        if cur.warning_count:
                            raise RuntimeError(f'{t}: MySQL insertion warnings')
                r['insert_seconds']=time.perf_counter()-t0
                t0=time.perf_counter(); r['readback']=readback(cur,rows); r['sql_validation']=diagnostics(cur); r['constraint_probes']=constraint_probes(cur,rows)
                # Probes were rolled back; compare again before committing.
                readback(cur,rows); r['validation_seconds']=time.perf_counter()-t0
                t0=time.perf_counter(); conn.commit(); r['commit_seconds']=time.perf_counter()-t0
                # Verify persisted data using a new transaction on the same session.
                r['committed_readback']=readback(cur,rows); conn.rollback()
                r['status']='passed'; save(); print(m, 'PASS', r['rows'], 'rows', flush=True)
            report['status']='passed'; save()
    except Exception as e:
        conn.rollback(); report['status']='failed'; report['error']=f'{type(e).__name__}: {e}'; save(); raise
    finally:
        conn.close(); print('Output:',out,flush=True)

if __name__=='__main__': main()
