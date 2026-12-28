"""Exercise the CLI parser, decoder, live checkpoints, saved mask and benchmark equivalence."""
from infer import *
from diagnostic import read,write,get
from data import ds
import io
folder=here/'checks';folder.mkdir(exist_ok=True)
ref=read(outputs/'09_Reviewed/Benchmark/res512_screen.csv')
ids,o,c=get('screen')
screen_masks=np.load(here/'debris_screen_128.npy')
suppressed={r['id'] for r in read(here/'glare_vetoes.csv') if r['group']=='screen' and int(r['bright_union'])}
examples=[j for j,r in enumerate(ref) if r['id'] in suppressed or screen_masks[j].any() or r['id'] in ('Rifat0166','Rifat0198','Rifat0218','Rifat0316','Rifat0366')]
models=[model(t) for t in ('res512','res256')]
details=[]
def run(photo,uid,decoder,side,ref):
    out=folder/(uid+'_'+decoder+'_'+str(side)+'.png')
    values=main([str(photo),str(out),'--grid',str(side),'--decode',decoder],models)
    actual=np.asarray(Image.open(out))>0
    delta=int((ref!=actual).sum())
    details.append(dict(uid=uid,**values,compared_to_cached_screen_or_benchmark_delta=delta))
    return delta
for j in examples:
    r=ref[j];uid=r['id'];assert ids[j]==uid
    photo=outputs/'02_Sources/JournalData'/r['path']
    expected=policy.masks(o[j],o[j],c[j],128,['guard'])['guard']&~screen_masks[j]
    if uid in suppressed:expected.fill(False)
    run(photo,uid,'screen',128,expected)
    run(photo,uid,'native',128,expected)
d=ds()
cases=np.load(here.parent/'Benchmark/bright_union_debris_512.npz')
idx=next(i for i,k in enumerate(cases['ids']) if cases['pred'][i].any() and str(k).lower().endswith('.jpg'))
uid=str(cases['ids'][idx]);source=next(r for r in d.rows if r['id']==uid)
p=folder/'original.jpg'
with p.open('xb') as f:f.write(d.read(source['photo']))
for side in [128,512]:
    z=np.load(here.parent/'Benchmark'/f'bright_union_debris_{side}.npz')
    run(p,'benchmark','native',side,z['pred'][idx])
write(here/'inference_checks.csv',details)
print(uid,[(x['uid'],x['decode'],x['compared_to_cached_screen_or_benchmark_delta']) for x in details if x['compared_to_cached_screen_or_benchmark_delta']])
