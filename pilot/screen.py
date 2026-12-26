from pilot.model_probe import models,toks,token,ROOT,read,write,DEVICE,AutoModelForMaskedLM,AutoModelForCausalLM
import torch,random,gc,time
out=ROOT/'experiments/system_v1'

def candidates():
    data=read(ROOT/'datasets/CounterFact/counterfact.json')
    random.Random(42).shuffle(data)
    seen=set()
    tasks=[]
    for r in data:
        q=r['requested_rewrite']
        sub=q['subject']
        old,new=[q[k]['str'] for k in ('target_true','target_new')]
        prompts=[q['prompt'].format(sub)]+r['paraphrase_prompts'][:2]+r['neighborhood_prompts'][:5]
        if sub in seen or len(prompts)!=8 or any('\ufffd' in p or p.strip()!=p for p in prompts):continue
        if any(None in (token(k,old),token(k,new)) or token(k,old)==token(k,new) for k in models):continue
        tasks.append(dict(id=r['case_id'],old=old,new=new,prompts=prompts))
        seen.add(sub)
    return tasks

@torch.inference_mode()
def extract(k,tasks,idx):
    tok=toks[k]
    bert=k=='bert-tiny'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    cls=AutoModelForMaskedLM if bert else AutoModelForCausalLM
    m=cls.from_pretrained(ROOT/'pretrained_models'/k,local_files_only=True,dtype=torch.float32).to(DEVICE).eval()
    def get(prompts):
        features=[];pred=[]
        for start in range(0,len(prompts),32):
            lines=prompts[start:start+32]
            b=tok([p+(' [MASK].' if bert else '') for p in lines],padding=True,return_tensors='pt').to(DEVICE)
            ix=(b.input_ids==tok.mask_token_id).int().argmax(1) if bert else b.attention_mask.sum(1)-1
            h=m.base_model(**b).last_hidden_state[torch.arange(len(lines),device=DEVICE),ix]
            if bert:h=m.cls.predictions.transform(h)
            features.append(h.cpu())
            pred.extend(m.get_output_embeddings()(h).argmax(1).tolist())
        return torch.cat(features),pred
    if idx is None:
        h,p=get([r['prompts'][0] for r in tasks])
        known=[i for i,r in enumerate(tasks) if p[i]==token(k,r['old'])]
        write(out/(k+'_screen.json'),dict(known=known,pred=p))
        torch.save(h,out/(k+'_h.pt'))
        print(k,len(tasks),len(known),flush=True)
    else:
        h,_=get([p for i in idx for p in tasks[i]['prompts']])
        head=m.get_output_embeddings()
        torch.save(dict(idx=idx,h=h,weight=head.weight.cpu(),bias=None if head.bias is None else head.bias.cpu()),out/(k+'_head.pt'))
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    tasks=candidates();write(out/'candidates.json',tasks)
    for k in models:
        extract(k,tasks,None);gc.collect();torch.cuda.empty_cache()
    known=[read(out/(k+'_screen.json'))['known'] for k in models]
    common=sorted(set.intersection(*map(set,known)))
    print('common',len(common),flush=True)
    write(out/'common.json',common)
    for k,ids in zip(models,known):
        extract(k,tasks,list(dict.fromkeys(ids[:500]+common[:100])));gc.collect();torch.cuda.empty_cache()
