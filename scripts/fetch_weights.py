import requests,hashlib,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
name=sys.argv[1]
repo={'gpt2':'openai-community/gpt2','Qwen3-0.6B':'Qwen/Qwen3-0.6B'}[name]
out=Path('pretrained_models')/name
out.mkdir(exist_ok=True)
info=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=30).json()
meta=next(f for f in info['siblings'] if f['rfilename']=='model.safetensors')
N=meta['size']; H=meta['lfs']['sha256']
url=f"https://huggingface.co/{repo}/resolve/{info['sha']}/model.safetensors"
target=out/'model.safetensors'
parts=out/'.parts'; parts.mkdir(exist_ok=True)
def get(start):
    end=min(N,start+16*1024**2)-1
    p=parts/str(start)
    for attempt in range(6):
        try:
            length=p.stat().st_size if p.exists() else 0
            if length==end-start+1:return p
            a=start+length
            with requests.get(url,headers={'Range':f'bytes={a}-{end}'},timeout=(15,55),stream=True) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{end}/{N}':raise ValueError((r.status_code,r.headers.get('Content-Range')))
                with p.open('ab') as f:
                    for b in r.iter_content(262144):f.write(b)
            if p.stat().st_size==end-start+1:return p
        except Exception as e:print(start,type(e).__name__,flush=True);time.sleep(2+attempt)
    raise RuntimeError(start)
if not target.exists():
    with ThreadPoolExecutor(8) as pool:files=list(pool.map(get,range(0,N,16*1024**2)))
    tmp=out/'verified.partial'
    with tmp.open('wb') as f:
        for p in files:f.write(p.read_bytes())
    with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==H
    if not target.exists():tmp.rename(target)
    else:tmp.unlink()
    for p in files:p.unlink()
    parts.rmdir()
print(name,H)
