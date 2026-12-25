"""Fetch public phase-one assets without changing installed Python packages."""
import os,sys,json,subprocess,hashlib,struct,gzip,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for f in ('references','datasets','pretrained_models'):Path(f).mkdir(exist_ok=True)
os.environ['GIT_TERMINAL_PROMPT']='0'
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','8')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','90')
items={}
def repo(name,path):
    dest=Path('references')/name
    if (dest/"SNAPSHOT_COMMIT").exists() and (dest/"README.md").exists():return (dest/"SNAPSHOT_COMMIT").read_text().strip()
    if not dest.exists():
        subprocess.run(['git','clone','--depth','1','https://github.com/'+path+'.git',str(dest)],check=True,timeout=300)
    return subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
def data(name):
    import torchvision.datasets as tv
    cls=getattr(tv,name)
    if name=='FashionMNIST':
        cls.mirrors=['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    folder='datasets/CIFAR10' if name=='CIFAR10' else 'datasets'
    sizes=[len(cls(folder,train=b,download=True)) for b in (True,False)]
    if sizes!=([50000,10000] if name=='CIFAR10' else [60000,10000]):raise ValueError(sizes)
    return sizes
def counter():
    import requests
    dest=Path('datasets/CounterFact/counterfact.json')
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.partial')
    if not dest.exists():
        with requests.get('https://rome.baulab.info/data/dsets/counterfact.json',timeout=(10,90),stream=True) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for b in r.iter_content(1048576):f.write(b)
    rows=json.loads((dest if dest.exists() else tmp).read_text('utf8'))
    if len(rows)<1000 or 'requested_rewrite' not in rows[0]:raise ValueError('unexpected CounterFact format')
    if not dest.exists():tmp.replace(dest)
    return len(rows)
def model(name,path):
    from huggingface_hub import HfApi,snapshot_download
    files=['config.json','vocab.txt','pytorch_model.bin'] if name=='bert-tiny' else ['config.json','generation_config.json','vocab.json','merges.txt','tokenizer.json','tokenizer_config.json','model.safetensors']
    info=HfApi().model_info(path,files_metadata=True,timeout=10)
    meta={v.rfilename:v for v in info.siblings}
    required=set(files)-{'generation_config.json','tokenizer_config.json'}
    if required-set(meta):raise ValueError(required-set(meta))
    out=Path('pretrained_models')/name
    if not all((out/f).exists() and (out/f).stat().st_size==meta[f].size for f in set(files)&set(meta)):
        snapshot_download(repo_id=path,revision=info.sha,local_dir=out,allow_patterns=files+['README.md','LICENSE*','special_tokens_map.json'],max_workers=2)
    for f in set(files)&set(meta):
        p=out/f
        if p.stat().st_size!=meta[f].size:raise ValueError(f)
        if meta[f].lfs:
            with p.open('rb') as h:
                if hashlib.file_digest(h,'sha256').hexdigest()!=meta[f].lfs.sha256:raise ValueError('checksum '+f)
    json.loads((out/'config.json').read_text('utf8'))
    return info.sha
for n,r in [('ROME','kmeng01/rome'),('MEMIT','kmeng01/memit'),('MQuAKE','princeton-nlp/MQuAKE'),('EasyEdit','zjunlp/EasyEdit')]:
    items[n]=lambda n=n,r=r:repo(n,r)
for n in ['MNIST','FashionMNIST','CIFAR10']:items[n]=lambda n=n:data(n)
items['CounterFact']=counter
for n,r in [('bert-tiny','prajjwal1/bert-tiny'),('gpt2','openai-community/gpt2'),('Qwen3-0.6B','Qwen/Qwen3-0.6B')]:
    items[n]=lambda n=n,r=r:model(n,r)
log=ROOT/'download_status.json'
results=json.loads(log.read_text('utf8')) if log.exists() else {}
failed=[]
for name in sys.argv[1:] or list(items):
    print('Checking',name,flush=True)
    try: results[name]={'ok':True,'result':items[name]()}
    except Exception as e:
        failed.append(name)
        results[name]={'ok':False,'error':type(e).__name__,'reason':str(e)[:300]}
    print(results[name],flush=True)
    log.write_text(json.dumps(results,indent=2,ensure_ascii=False),'utf8')
sys.exit(bool(failed))
