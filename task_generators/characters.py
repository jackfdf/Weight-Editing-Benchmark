"""New synthetic pilot, not a reconstruction of the old training data."""
import itertools,random,json
from pathlib import Path
dst=Path(__file__).resolve().parents[1]/'datasets'/'character_pilot'
dst.mkdir(exist_ok=True)
rules={'A':[0,3,2,4,1],'B':[1,0,3,4,2],'C':[4,1,3,2,0]}
def apply(k,x):
    return ''.join(x[i] for i in rules[k])
assert apply('B',apply('A','ABCDE'))=='DAEBC'
pairs=list(itertools.permutations(rules,2))
assert all(apply(a,apply(b,'ABCDE'))!=apply(b,apply(a,'ABCDE')) for a,b in pairs)
samples=list(itertools.permutations('ABCDEFGH',5))
random.Random(42).shuffle(samples)
seen=set()
for split,n in [('support',20),('validation',40),('test',128)]:
    pool=[]
    while len(pool)<n:
        x=''.join(samples.pop())
        outputs={apply(k,x) for k in rules}|{apply(b,apply(a,x)) for a,b in pairs}|{x}
        if seen.isdisjoint(outputs):pool.append(x)
    seen.update(v for x in pool for v in [x]+[apply(k,x) for k in rules]+[apply(b,apply(a,x)) for a,b in pairs])
    rows=[]
    for x in pool:
        if split=='support':
            rows.extend(dict(x=x,rule=a,y=apply(a,x)) for a in rules)
        else:
            rows.extend(dict(x=x,first=a,second=b,mid=apply(a,x),y=apply(b,apply(a,x))) for a,b in pairs)
    (dst/(split+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(split,len(rows))
(dst/'rules.json').write_text(json.dumps(rules,indent=2))
