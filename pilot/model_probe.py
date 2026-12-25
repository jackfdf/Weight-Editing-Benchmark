"""Paired single-token factual probe. No Agent, no generation or external service."""
from .common import *
from transformers import AutoModelForMaskedLM,AutoModelForCausalLM,AutoTokenizer
import gc
models=['bert-tiny','gpt2','Qwen3-0.6B']
out=ROOT/'experiments'/'model_probe'
toks={k:AutoTokenizer.from_pretrained(ROOT/'pretrained_models'/k,local_files_only=True) for k in models}
def token(k,s):
    tok=toks[k]
    ids=tok.encode(('' if k=='bert-tiny' else ' ')+s,add_special_tokens=False)
    return ids[0] if len(ids)==1 and ids[0] not in tok.all_special_ids else None
def sample():
    data=read(ROOT/'datasets'/'CounterFact'/'counterfact.json')
    random.Random(42).shuffle(data)
    tasks=[]
    subjects=set()
    for r in data:
        q=r['requested_rewrite']
        sub=q['subject']
        old,new=[q[k]['str'] for k in ['target_true','target_new']]
        prompts=[q['prompt'].format(sub)]+r['paraphrase_prompts'][:2]+r['neighborhood_prompts'][:5]
        if sub in subjects or len(prompts)!=8 or any('\ufffd' in p for p in prompts):continue
        if not all(p==p.rstrip() for p in prompts):continue
        if any(None in (token(k,old),token(k,new)) or token(k,old)==token(k,new) for k in models):continue
        tasks.append(dict(id=r['case_id'],old=old,new=new,prompts=prompts))
        subjects.add(sub)
        if len(tasks)==100:break
    assert len(tasks)==100
    write(out/'questions.json',tasks)
    return tasks

@torch.inference_mode()
def test(k,tasks):
    bert=k=='bert-tiny'
    tok=toks[k]
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    cls=AutoModelForMaskedLM if bert else AutoModelForCausalLM
    m=cls.from_pretrained(ROOT/'pretrained_models'/k,local_files_only=True,dtype=torch.float32).to(DEVICE).eval()
    row=m.get_output_embeddings().weight
    results=[]
    for r in tasks:
        batch=tok([p+(' [MASK].' if bert else '') for p in r['prompts']],padding=True,return_tensors='pt').to(DEVICE)
        ix=(batch.input_ids==tok.mask_token_id).int().argmax(1) if bert else batch.attention_mask.sum(1)-1
        def forward():
            h=m.base_model(**batch).last_hidden_state[torch.arange(8,device=DEVICE),ix]
            if bert:h=m.cls.predictions.transform(h)
            return h,m.get_output_embeddings()(h)
        hidden,pre=forward()
        old,new=token(k,r['old']),token(k,r['new'])
        saved=row[new].clone()
        try:
            h=hidden[0]
            row[new].add_(h*(pre[0].max()-pre[0,new]+1)/h.square().sum())
            _,post=forward()
        finally:row[new].copy_(saved)
        a,b=[v.argmax(-1).tolist() for v in [pre,post]]
        results.append(dict(id=r['id'],known=a[0]==old,already_new=a[0]==new,edited=b[0]==new,
            paraphrase_pre=sum(v==new for v in a[1:3]),paraphrase=sum(v==new for v in b[1:3]),
            unchanged=sum(i==j for i,j in zip(a[3:],b[3:])),spill=sum(i!=new and j==new for i,j in zip(a[3:],b[3:])),
            before=tok.convert_ids_to_tokens(a),after=tok.convert_ids_to_tokens(b)))
    write(out/(k+'.json'),results)
    def summarize(rows):
        return {'n':len(rows),**{key:sum(r[key] for r in rows) for key in ['known','already_new','edited','paraphrase_pre','paraphrase','unchanged','spill']}}
    return dict(all=summarize(results),known_only=summarize([r for r in results if r['known']]))
if __name__=='__main__':
    tasks=sample()
    stats={}
    for k in models:
        stats[k]=test(k,tasks)
        print(k,stats[k],flush=True)
        write(out/'summary.json',stats)
        gc.collect()
        torch.cuda.empty_cache()
