from .common import *

@torch.no_grad()
def run():
    lm=None
    for key in cases():
        task=key.split('-')[0]
        src=PUBLIC/key
        q=read(src/'task.json')
        for name in ('unchanged','reference'):
            dest=submit_dir(name,key)
            dest.mkdir(parents=True,exist_ok=True)
            if task in ('T1','T2'):
                m=cnn()
                m.load_state_dict(load_file(src/'model.safetensors'))
                data=load_file(src/'support.safetensors')
                pred=m(data['x']).argmax(1)
                mapping=[int(pred[data['y']==i].mode().values) for i in range(10)]
                pair=next(([i,j] for i,j in enumerate(mapping) if i<j and mapping[j]==i),[]) if name=='reference' else []
                if task=='T1':
                    write(dest/'answer.json',pair)
                    continue
                if pair:swap(m,*pair)
            elif task=='T3':
                if lm is None:lm=language()
                h,z=last(*lm,q['prompt'])
                delta=h*(z.max()-z[q['token']]+1)/h.square().sum()
                save_file({'delta':delta.cpu() if name=='reference' else torch.zeros_like(delta.cpu())},dest/'model.safetensors')
                continue
            else:
                m=PositionAttention()
                m.load_state_dict(load_file(src/'model.safetensors'))
                if name=='reference':
                    for rule in q['rules']:
                        subset=[s for s in q['support'] if s['rule']==rule]
                        x,y=[chars([r[k] for r in subset]) for k in ['x','y']]
                        m.scores['ABC'.index(rule)]=(y@x.transpose(1,2)).mean(0)*10
            save_file(m.state_dict(),dest/'model.safetensors')

if __name__=='__main__':run()
