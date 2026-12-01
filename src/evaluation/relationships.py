from collections import Counter
from .integrity import FK,PK

def tv(a,b):
    na=sum(a.values()); nb=sum(b.values())
    if not na or not nb: return None
    return .5*sum(abs(a.get(k,0)/na-b.get(k,0)/nb) for k in a.keys()|b.keys())

def degrees(keys,child,col,parent):
    p=set(keys[parent][PK[parent][0]].dropna()); counts=Counter(keys[child][col].dropna())
    return Counter(counts.get(k,0) for k in p)

def evaluate(data,keys,ref,refkeys):
    out={}
    for child,col,parent in FK:
        a=degrees(refkeys,child,col,parent); b=degrees(keys,child,col,parent)
        out[f'{parent}->{child}.{col}']={'reference_degree_histogram':dict(sorted(a.items())),'degree_histogram':dict(sorted(b.items())),'degree_tvd':tv(a,b),'parents_without_children':b.get(0,0),'reference_parents_without_children':a.get(0,0),'parent_pk_unique':not keys[parent][PK[parent]].duplicated().any()}
    for name,d in [('reference',ref),('candidate',data)]:
        items=d['order_items']; pairs=items[['order_id','product_id']]; out[f'{name}_order_product_pairs']={'duplicates_beyond_first':int(pairs.duplicated().sum()),'rows_in_repeated_pairs':int(pairs.duplicated(keep=False).sum())}
    return out
