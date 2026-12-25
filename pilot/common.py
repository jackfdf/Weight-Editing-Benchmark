"""Controlled pilot. Only public/ is an editor input."""
import os, json, itertools, random
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', USE_TF='0')
import torch
from torch import nn
from safetensors.torch import save_file,load_file

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments'/'pilot_v1'
PUBLIC=RUN/'public'
PRIVATE=RUN/'private'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)

def read(p): return json.loads(p.read_text('utf8'))
def write(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),'utf8')

def cnn():
    return nn.Sequential(nn.Conv2d(1,12,5),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(12,20,5),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(320,10))

def swap(m,i,j):
    with torch.no_grad():
        for p in m[-1].parameters():p[[i,j]]=p[[j,i]]

class PositionAttention(nn.Module):
    """Controlled positional attention, input [batch,5,8] and ordered operations."""
    def __init__(self):
        super().__init__()
        self.scores=nn.Parameter(torch.zeros(4,5,5))
        with torch.no_grad():
            self.scores[3]=torch.eye(5).flip(0)*10  # old skill: reverse
    def forward(self,x,order):
        for k in order:x=self.scores[k].softmax(-1)@x
        return x

def chars(strings):
    return nn.functional.one_hot(torch.tensor([[ord(c)-65 for c in s] for s in strings]),8).float()

def language():
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=ROOT/'pretrained_models'/'gpt2'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True).eval().to(DEVICE)
    return tok,m

def last(tok,m,prompt):
    ids=tok(prompt,return_tensors='pt').input_ids.to(DEVICE)
    h=m.transformer(ids,use_cache=False).last_hidden_state[0,-1]
    return h,m.lm_head(h)

def submit_dir(folder,key):
    return RUN/'submissions'/folder/key

def cases(): return read(PUBLIC/'index.json')
