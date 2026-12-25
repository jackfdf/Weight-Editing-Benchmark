from pathlib import Path
import sys,os,json,torch,gc
os.environ['HF_HUB_OFFLINE']='1'
os.environ['USE_TF']='0'
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForMaskedLM
root=Path(__file__).resolve().parents[1]
for name in sys.argv[1:] or ['bert-tiny','gpt2','Qwen3-0.6B']:
    path=root/'pretrained_models'/name
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    cls=AutoModelForMaskedLM if name=='bert-tiny' else AutoModelForCausalLM
    model=cls.from_pretrained(path,local_files_only=True,dtype='auto').eval()
    batch=tok('The capital of France is [MASK].' if name=='bert-tiny' else 'Hello world',return_tensors='pt')
    with torch.inference_mode():logits=model(**batch).logits
    assert torch.isfinite(logits).all()
    result=dict(name=name,params=sum(p.numel() for p in model.parameters()),shape=list(logits.shape),offline=True)
    print(result,flush=True)
    (root/'experiments'/f'{name}_offline.json').write_text(json.dumps(result,indent=2))
    del model,tok,logits
    gc.collect()

