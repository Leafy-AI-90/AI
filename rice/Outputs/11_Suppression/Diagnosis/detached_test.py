from derive import *
from detached import detached
from data import ds
import sys
sys.path.insert(0,str(root/'10_Round2/Code'))
from policy import masks
bench=root/'11_Suppression/Benchmark';maps=root/'10_Round2/Maps'
def run():
 result=[]
 for grid in (128,512):
  z=np.load(bench/f'guard_control_{grid}.npz');print(z.files)
 gg=np.load(bench/'guard_control_128.npz')
 d=ds()
 cases=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 assert [r['id'] for r in cases]==list(gg['ids'])
 for j,r in enumerate(cases):
  im=d.pair(r)[0]
  result.append(dict(group='benchmark',id=r['id'],label=r['label'],veto=int(detached(im,gg['pred'][j])),before='',after=''))
 o,c=[np.load(maps/(k+'_screen.npy'),mmap_mode='r') for k in ['res512','res256']]
 rows=read(out/'all_screen_diagnostics.csv')
 for j,r in enumerate(rows):
  x=masks(o[j],o[j],c[j],128,['guard'])['guard']
  veto=False
  if x.any():
   with Image.open(src/r['path']) as im:
    im.draft('RGB',(480,480));veto=detached(im,x)
  result.append(dict(group='screen',id=r['id'],label=r['source_label'],veto=int(veto),before=int(r['flag']),after=int(r['flag'])*int(not veto)))
 save('detached_controls.csv',result)
 print([(r['id'],r['label'],r['before']) for r in result if r['veto']])
 print(Counter(r['label'] for r in result if r['after']))
 details=read(bench/'per_screen.csv')
 alerts=[r for r in rows if r['number']]
 counts=[]
 for name in sorted({r['method'] for r in details}):
  x={r['id']:int(r['flag']) for r in details if r['method']==name}
  g=Counter(r['visual_group'] for r in alerts if x[r['id']])
  counts.append(dict(method=name,alerts=sum(g.values()),**{c:g[c] for c in classes.values()}))
 save('residual_counts.csv',counts)
 print(counts[-2:])
if __name__=='__main__':run()

