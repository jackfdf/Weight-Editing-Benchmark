from pathlib import Path
import requests,zipfile,shutil,concurrent.futures
def download(repo):
    name=repo.split('/')[1]
    rev={'EasyEdit':'872503ea2ca19e4d73eeb915b76582394d052d50','MQuAKE':'fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd'}[name]
    root=Path('references')
    if (root/name).exists():return
    arc=root/(name+'.zip')
    with requests.get('https://codeload.github.com/'+repo+'/zip/'+rev,stream=True,timeout=120) as r:
        r.raise_for_status()
        with arc.open('wb') as f:
            for b in r.iter_content(262144):f.write(b)
    with zipfile.ZipFile(arc) as z:
        assert z.testzip() is None
        for n in z.namelist():
            assert n.startswith(name+'-'+rev+'/') and '..' not in Path(n).parts
        z.extractall(root)
    (root/(name+'-'+rev)).rename(root/name)
    (root/name/'SNAPSHOT_COMMIT').write_text(rev)
    print(name,rev,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(download,['zjunlp/EasyEdit','princeton-nlp/MQuAKE']))


