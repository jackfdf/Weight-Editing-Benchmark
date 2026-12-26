"""Build a portable, offline case viewer from saved language-model predictions."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from .extended_cases import OUT,ROOT,ORDERS,read
from .extended_analysis import LM,LAST,MIDDLE


def collect(partial=False):
    items=read(OUT/"cases.json")
    n=len(items)
    runs=[]
    tokens={}
    for name in LM:
        folder=ROOT/"pretrained_models"/name
        if name=="bert-tiny":
            vocab=(folder/"vocab.txt").read_text(encoding="utf8").splitlines()
            decode=lambda i:vocab[i]
        else:
            tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
            decode=lambda i:tok.decode([i],skip_special_tokens=False).strip()
        values={}
        for method in ((list(MIDDLE) if name=="gpt2" else [])+list(LAST)):
            directory=OUT/"stream" if method in MIDDLE else OUT/"readout"/name
            for seed in ORDERS:
                path=directory/f"{method}_{seed}.json"
                if partial and not path.exists():
                    continue
                data=read(path)
                meta=read(directory/"setup.json")
                width=8 if method in MIDDLE else 10
                targets=meta.get("targets",meta.get("new"))
                final=data["rows"][-1]["all"] if method in MIDDLE else data["final"]
                trace=data["trace"]
                trace[-1]=final[:width*n:width]
                order=data["order"]
                alt={}
                for row in data.get("rows",[]):
                    if "alternate" in row:
                        alt[row["step"]]=[row["alt"],row["alternate"]]
                        for z in row["alternate"]:
                            if z not in values:
                                values[z]=decode(z)
                snapshot=[]
                for t,i in enumerate(order,1):
                    changes=[]
                    for step in range(t,n+1):
                        z=trace[step][i]
                        if not changes or changes[-1][1]!=z:
                            changes.append([step,z])
                            if z not in values:
                                values[z]=decode(z)
                    p=width*i
                    para=sum(a==targets[i] for a in final[p+1:p+3])
                    side=sum(a==b for a,b in zip(final[p+3:p+8],meta["base"][p+3:p+8]))
                    snapshot.append([i,targets[i],changes,para,side])
                runs.append(dict(model=name,method=method,seed=seed,rows=snapshot,branches=alt))
        tokens[name]=values
    if not partial:
        assert len(runs)==55
    return dict(items=[dict(id=t["id"],sub=t["subject"],prompt=t["prompts"][0],old=t["old"],
             new=t["new"],relation=t["relation"]) for t in items],tokens=tokens,runs=runs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    content=collect(args.partial)
    page=Path(__file__).with_name("extended_view.html").read_text(encoding="utf8")
    raw=json.dumps(content,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    file=OUT/("preview.html" if args.partial else "逐题查看连续编辑.html")
    file.write_text(page.replace("__RECORDS__",raw),encoding="utf8")
    print(file,len(content["runs"]),file.stat().st_size)
