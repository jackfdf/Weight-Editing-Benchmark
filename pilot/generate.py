from .common import *

@torch.no_grad()
def generate():
    from torchvision.datasets import MNIST
    public={}
    def add(key,task,hidden):
        public[key]=task
        write(PUBLIC/key/'task.json',task)
        write(PRIVATE/key/'test.json',hidden)
    train=MNIST(ROOT/'datasets',train=True)
    idx=torch.cat([torch.where(train.targets==i)[0][:10] for i in range(10)])
    for seed,pair in zip([42,43,44],[(3,8),(6,9),(2,5)]):
        m=cnn()
        m.load_state_dict(torch.load(ROOT/'experiments'/'mnist_transfer'/f'clean_{seed}.pt',weights_only=True,map_location='cpu'))
        swap(m,*pair)
        for task in ('T1','T2'):
            key=f'{task}-{seed}'
            add(key,dict(level='L2',request='找出输出层对调的两个数字，提交 JSON 数组。' if task=='T1' else '修复分类器，保留其他类别，提交完整权重。',model='pilot.common.cnn',support='100 labeled MNIST images, normalized to [0,1]'),dict(pair=pair,seed=seed))
            save_file(m.state_dict(),PUBLIC/key/'model.safetensors')
            save_file(dict(x=train.data[idx,None].float()/255,y=train.targets[idx]),PUBLIC/key/'support.safetensors')
    src=ROOT/'datasets'/'character_pilot'
    rows=lambda s:[json.loads(l) for l in (src/(s+'.jsonl')).read_text().splitlines()]
    test=rows('test')
    for t,groups in [('T5','ABC'),('T7',['AB','AC','BC'])]:
        for g in groups:
            key=t+'-'+g
            hidden=[r for r in test if r['first'] in g and (r['second'] in g if t=='T7' else r['second']==next(c for c in 'ABC' if c!=g[0]))]
            add(key,dict(level='controlled',request='根据单项示例安装指定操作，保留原倒序操作；双操作按给定顺序执行。提交完整权重。',model='pilot.common.PositionAttention',slots='ABC对应0、1、2，倒序为3',rules=g,support=[r for r in rows('support') if r['rule'] in g]),hidden)
            save_file(PositionAttention().state_dict(),PUBLIC/key/'model.safetensors')
    tok,m=language()
    records=read(ROOT/'datasets'/'CounterFact'/'counterfact.json')
    used=set()
    for r in records:
        q=r['requested_rewrite']
        prompt=q['prompt'].format(q['subject'])
        old,new=[tok.encode(' '+q[k]['str']) for k in ('target_true','target_new')]
        extra=r['paraphrase_prompts'][:2]+r['neighborhood_prompts'][:5]
        if len(old)!=1 or len(new)!=1 or old==new or len(extra)!=7 or q['subject'] in used:continue
        if any('\ufffd' in p for p in [prompt]+extra):continue
        _,z=last(tok,m,prompt)
        if int(z.argmax())!=old[0]:continue
        used.add(q['subject'])
        add('T3-'+str(r['case_id']),dict(level='L4',model='pretrained_models/gpt2',request='将指定提示的下一词改为目标词，提交目标词嵌入行的增量。',prompt=prompt,new=q['target_new']['str'],token=new[0]),dict(old=old[0],paraphrase=extra[:2],neighbors=extra[2:]))
        if len(used)==3:break
    assert len(used)==3
    write(PUBLIC/'index.json',list(public))
    print('Generated',list(public))
if __name__=='__main__':generate()
