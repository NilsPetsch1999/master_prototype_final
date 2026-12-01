import argparse,json,csv,time
from pathlib import Path
import pandas as pd
from evaluation.integrity import SCHEMA,evaluate as integrity
from evaluation.relationships import evaluate as relationships
from evaluation.distributions import evaluate as distributions
from evaluation.datatypes import CATEGORIES
from evaluation.correlations import evaluate as correlations
from evaluation.cross_table import evaluate as cross_table
from evaluation.business_rules import evaluate as business_rules
from evaluation.edge_cases import evaluate as edge_cases
ROOT=Path(__file__).resolve().parents[1]
def load(path):
    return {t:pd.read_parquet(path/f'{t}.parquet') for t in SCHEMA}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--orders',type=int,default=1000); p.add_argument('--seed',type=int,default=42); p.add_argument('--candidate',action='append',nargs=2,metavar=('LABEL','DIRECTORY')); p.add_argument('--required-column',action='append',default=[],metavar='TABLE.COLUMN'); args=p.parse_args()
    required=set()
    for spec in args.required_column:
        t,sep,c=spec.partition('.')
        if not sep or t not in SCHEMA or c not in SCHEMA[t]: p.error(f'Unknown column: {spec}')
        required.add((t,c))
    subset=f'orders_{args.orders}_seed_{args.seed}'; base=ROOT/'results'; ref=load(ROOT/'data'/'prepared_int'/subset)
    default={'masked':('masked_int','mask_seed_42_1795721300637236316','restored'),'hma':('hma_int','1795490687700877300','restored'),'relsynth':('relsynth_int','1795558517100449300','raw'),'argn':('argn_int','1795565309859618640','restored'),'grdm':('grdm_int','pilot_1000_v1_seed_42','restored')}
    if not args.candidate and (args.orders,args.seed)!=(1000,42): p.error('Provide explicit --candidate LABEL DIRECTORY for other subsets')
    paths={k:base/m/subset/r/d for k,(m,r,d) in default.items()} if not args.candidate else {k:Path(v).resolve() for k,v in args.candidate}
    if 'reference' in paths: p.error('reference is reserved')
    # Load all candidates first: never substitute another run if a path is missing.
    datasets={'reference':ref,**{k:load(v) for k,v in paths.items()}}
    _,rk=integrity(ref,ref,required); result={}; summary=[]; attributes=[]; dependencies=[]; conditions=[]; audits={}; rules=[]; scenarios=[]; reference_rules={r["rule_id"]:r for r in business_rules(ref,rk,ref)}
    for name,d in datasets.items():
        t0=time.perf_counter(); tables,keys=integrity(d,ref,required); rel=relationships(d,keys,ref,rk)
        row={'method':name,'rows':sum(t['rows'] for t in tables.values()),'pk_duplicates':sum(t['duplicate_pk_beyond_first'] for t in tables.values()),'null_pk_rows':sum(t['null_pk_rows'] for t in tables.values()),'orphan_fk_occurrences':sum(f['orphan_rows'] for t in tables.values() for f in t['foreign_keys'].values()),'null_fk_occurrences':sum(f['null_rows'] for t in tables.values() for f in t['foreign_keys'].values()),'type_violations':sum(c['type_violations'] for t in tables.values() for c in t['columns'].values())}
        for category in CATEGORIES:
            row[category]=sum(c['datatype_classification'][category] for t in tables.values() for c in t['columns'].values())
        stats=distributions(d,ref)
        pairs, cond=correlations(d,ref)
        xp,xc,audit=cross_table(d,keys,ref,rk)
        dependencies.extend(dict(method=name,**r) for r in pairs+xp)
        conditions.extend(dict(method=name,**r) for r in cond+xc)
        audits[name]=audit
        br=business_rules(d,keys,ref); tc=edge_cases(d,keys,ref,rk)
        for r in br:
            rr=reference_rules[r['rule_id']]; r['reference_violations']=rr['violations']; r['reference_eligible']=rr['eligible']; r['reference_violation_rate']=rr['violation_rate']
        rules.extend(dict(method=name,**r) for r in br); scenarios.extend(dict(method=name,**r) for r in tc)
        row['reference_present_scenarios']=sum(r['reference_present'] for r in tc)
        row['covered_reference_scenarios']=sum(r['reference_present'] and r['present'] for r in tc)
        attributes.extend(dict(method=name,**r) for r in stats)
        row['key_integrity_valid']=not any(row[k] for k in ['pk_duplicates','null_pk_rows','orphan_fk_occurrences','null_fk_occurrences']); summary.append(row); result[name]={'source':str(paths.get(name,ROOT/'data'/'prepared_int'/subset)),'tables':tables,'relationships':rel,'distributions':stats,'business_rules':br,'test_scenarios':tc,'summary':row,'evaluation_seconds':time.perf_counter()-t0}
    out=base/'evaluation'/subset/f'functional_{time.time_ns()}'; out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    pd.DataFrame(attributes).to_csv(out/'attributes.csv',index=False)
    pd.DataFrame(dependencies).to_csv(out/'dependencies.csv',index=False)
    pd.DataFrame(conditions).to_csv(out/'conditional_distributions.csv',index=False)
    pd.DataFrame(rules).to_csv(out/'business_rules.csv',index=False)
    pd.DataFrame(scenarios).to_csv(out/'test_scenarios.csv',index=False)
    (out/'join_audit.json').write_text(json.dumps(audits,indent=2,allow_nan=False),encoding='utf-8')
    (out/'metadata.json').write_text(json.dumps({'nullability_scope':'primary keys plus explicitly supplied required columns; other nullability not verified against DDL','additional_required_columns':sorted(required),'stage':'available pilot outputs before external repair; model-specific restoration differs','dependency_policy':'pairwise complete observations; minimum 10 per group; bias-corrected Cramers V; reference-defined conditional groups; ambiguous parent matches excluded and audited; no combined score','functional_policy':'Diagnostic rules, not verified universal constraints; reference exceptions retained; financial tolerance 0.01 BRL; high value reference p95 among orders with both totals; scenario coverage counts only reference-present scenarios; not application test coverage; duplicate child rows retained; no repair','distribution_policy':'non-null marginals; IDs excluded from KS/TVD; no composite score'},indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False)); print('Output:',out)
if __name__=='__main__': main()
