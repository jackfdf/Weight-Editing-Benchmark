from pathlib import Path
import docx,json
from hashlib import sha256
root=Path(__file__).resolve().parents[1]
src=root/'模型权重编辑 Benchmark 构建方案.docx'
d=docx.Document(src)
keys={4:'levels',5:'tasks',6:'dimensions',7:'stages',8:'controls',10:'tools',11:'permissions',12:'budgets',13:'splits',14:'metrics',15:'criteria',16:'repeats',17:'boards',18:'selection'}
spec={'source':src.name,'sha256':sha256(src.read_bytes()).hexdigest()}
for i,key in keys.items():
    rows=[[c.text for c in r.cells] for r in d.tables[i].rows]
    spec[key]=[dict(zip(rows[0],r)) for r in rows[1:]]
assert [r['编号'] for r in spec['tasks']]==['T'+str(i) for i in range(1,11)]
assert len(spec['levels'])==5
(root/'configs'/'proposal.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),'utf8')
