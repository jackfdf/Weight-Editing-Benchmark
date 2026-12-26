from .screen import *
def verify(k):
    tasks=read(out/'candidates.json')
    data=torch.load(out/(k+'_head.pt'),weights_only=True)
    saved=read(out/(k+'_details.json'))
    ids=data['idx']
    order=random.Random(11).sample(saved['common_rows'],100)
    h=data['h'].reshape(len(ids),8,-1).to(DEVICE)
    w=data['weight'].to(DEVICE)
    b=data['bias']
    if b is not None:b=b.to(DEVICE)
    for i in order:
        x=h[i,0]
        y=token(k,tasks[ids[i]]['new'])
        z=torch.nn.functional.linear(x,w,b)
        if int(z.argmax())!=y:w[y]+=(z.max()-z[y]+1)*x/x.square().sum()
    pred=torch.cat([torch.nn.functional.linear(v,w,b).argmax(1) for v in h[order].flatten(0,1).split(64)]).cpu()
    ref=torch.tensor(saved['traces']['rank1-11-1-100']['answers']).flatten()
    print(k,int((pred==ref).sum()),len(ref),flush=True)
    return int((pred==ref).sum())
if __name__=='__main__':write(out/'full_matrix_check.json',{k:verify(k) for k in models})
