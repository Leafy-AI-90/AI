"""Exploratory screen gating only. No fitting."""
import csv, json,time
from candidates import *
here=Path(__file__).resolve().parent
outputs=here.parents[1]
mapsdir=outputs/'10_Round2'/'Maps'
def get(group):
    ids=None;arrays=[]
    for name in ['res512','res256']:
        p=mapsdir/(name+'_'+group+'.npy')
        order=json.loads(p.with_suffix('.json').read_text())['ids']
        assert ids is None or ids==order;ids=order
        arrays.append(np.load(p,mmap_mode='r'))
    return ids,*arrays
def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def screen():
    ids,a,b=get('screen')
    pred=masks(a,b,128)
    refs=read(outputs/'09_Reviewed/Benchmark/res512_screen.csv')
    assert [r['id'] for r in refs]==ids
    positive=np.array([r['source_label']=='Blast' for r in refs])
    result=[]
    for k,v in pred.items():
        flags=np.array([policy.regions(x)[1][1:].max(initial=0)>=8 for x in v])
        result.append(dict(method=k,blast=int(sum(positive&flags)),healthy=int(sum(~positive&flags))))
    print(result,flush=True);write(here/'screen_first_pass.csv',result)
if __name__=='__main__':screen()
