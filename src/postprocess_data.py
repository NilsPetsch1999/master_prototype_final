import argparse,json,time,subprocess,sys
from pathlib import Path
from collections import Counter
from evaluate_data import ROOT,load
from normalization.pipeline import normalize,repair,validate

DEFAULT={'masked':('masked_int','mask_seed_42_1795721300637236316','restored'),'hma':('hma_int','1795490687700877300','restored'),'relsynth':('relsynth_int','1795558517100449300','raw'),'argn':('argn_int','1795565309859618640','restored'),'grdm':('grdm_int','pilot_1000_v1_seed_42','restored')}

def save(data,path):
    path.mkdir(parents=True,exist_ok=False)
    for t,df in data.items(): df.to_parquet(path/f'{t}.parquet',index=False)

def write(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--orders',type=int,default=1000); p.add_argument('--seed',type=int,default=42); p.add_argument('--candidate',action='append',nargs=2); p.add_argument('--evaluate',action='store_true'); a=p.parse_args()
    subset=f'orders_{a.orders}_seed_{a.seed}'; base=ROOT/'results'
    if not a.candidate and (a.orders,a.seed)!=(1000,42): p.error('Explicit candidates required for other subsets')
    paths={k:base/m/subset/r/d for k,(m,r,d) in DEFAULT.items()} if not a.candidate else {k:Path(v).resolve() for k,v in a.candidate}
    if any(not k.isidentifier() or k=='reference' for k in paths): p.error('Invalid candidate label')
    for path in paths.values():
        if not path.is_dir(): p.error(f'Missing input: {path}')
    out=base/'postprocessing_int'/subset/f'run_{time.time_ns()}'; out.mkdir(parents=True,exist_ok=False); summaries={}
    for name,path in paths.items():
        t0=time.perf_counter(); data=load(path); load_seconds=time.perf_counter()-t0
        t0=time.perf_counter(); norm,audit,maps=normalize(data); normalization_seconds=time.perf_counter()-t0
        t0=time.perf_counter(); before=validate(norm,True); normalization_validation_seconds=time.perf_counter()-t0
        t0=time.perf_counter(); fixed,changes=repair(norm); repair_seconds=time.perf_counter()-t0
        t0=time.perf_counter(); save(norm,out/name/'normalized'); save(fixed,out/name/'repaired'); write_seconds=time.perf_counter()-t0
        categories=Counter(); [categories.update(v) for v in audit.values()]
        summary={'source':str(path),'rows':sum(len(x) for x in norm.values()),'datatype_classification_before':dict(categories),'remapped_distinct_by_namespace':{k:len(v) for k,v in maps.items()},'duplicate_pk_before_repair':sum(r['duplicate_pk_beyond_first'] for r in before.values()),'changed_sequence_cells':len(changes),'duplicate_pk_after_repair':0,'timing_seconds':{'load':load_seconds,'normalization':normalization_seconds,'normalization_validation':normalization_validation_seconds,'repair_including_validation':repair_seconds,'parquet_write_both_stages':write_seconds}}
        write(out/name/'report.json',dict(summary,columns=audit)); write(out/name/'repair_changes.json',changes)
        # Only generated nonnumeric ID translations; no original customer mapping or secret.
        write(out/name/'identifier_translation.json',maps); summaries[name]=summary
        print(name, 'precision:',categories['precision_adjustment'],'ID cells:',categories['identifier_remapping'],'PK repaired:',len(changes),flush=True)
    write(out/'summary.json',summaries)
    print('Output:',out,flush=True)
    if a.evaluate:
        for stage in ('normalized','repaired'):
            cmd=[sys.executable,str(ROOT/'src/evaluate_data.py'),'--orders',str(a.orders),'--seed',str(a.seed)]
            for name in paths: cmd+=['--candidate',name,str(out/name/stage)]
            print('Evaluating:',stage,flush=True); subprocess.run(cmd,check=True)
if __name__=='__main__': main()
