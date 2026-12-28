from diagnostic import *
from optical import vetoes,policies as rgb
from PIL import Image
def photos(group):
    if group=='screen':
        rr=[r for r in read(outputs/'05_Benchmark/photo_screen_details.csv') if r['method']=='encoder']
        for r in rr:
            with Image.open(outputs/'02_Sources'/'JournalData'/r['path']) as im:
                im.draft('RGB',(480,480));yield r['id'],im.convert('RGB')
    else:
        from data import ds
        d=ds()
        for r in d.rows:
            if r['role'] in (['dev'] if group=='dev' else ['primary','challenge','external']):
                yield r['id'],Image.open(__import__('io').BytesIO(d.read(r['photo']))).convert('RGB')
def generate():
    rows=[]
    for group in ['benchmark','dev','screen']:
        ids,a,b=get(group)
        for j,(uid,im) in enumerate(photos(group)):
            assert uid==ids[j]
            decision=vetoes(a[j],b[j],im)
            rows.append(dict(group=group,id=uid,**{k:int(v) for k,v in decision.items()}))
        assert j+1==len(ids);print(group,len(ids),flush=True)
    write(here/'optical_vetoes.csv',rows)
    ref=read(outputs/'09_Reviewed/Benchmark/res512_screen.csv')
    result=[]
    selected=[r for r in rows if r['group']=='screen']
    gate=[r for r in read(outputs/'10_Round2/Benchmark/guard_control.csv') if r['group']=='screen']
    assert [r['id'] for r in selected]==[r['id'] for r in gate]==[r['id'] for r in ref]
    for method in rgb:
        lost=[r['source_label'] for r,x,g in zip(ref,selected,gate) if x[method] and int(g['without_new'])]
        result.append(dict(method=method,blast_lost=lost.count('Blast'),healthy_removed=lost.count('Healthy')))
    print(result);write(here/'optical_first_pass.csv',result)
if __name__=='__main__':generate()

