from map17 import *
sys.path.insert(0,str(prior/'Independent'))
import compare as previous
sys.path[:0]=[str(prior/'Independent/Healthy'),str(prior/'Independent/Spatial'),str(root/'Fusion'),str(root/'Training')]
from scipy.ndimage import label
ctrl=['A_filtered','combined']
extra=['M_raw','M_filtered','separate','detail','learned','fusion','margin','joint']
names=ctrl+extra
fusion_names=extra[2:]
def component(m):
 assert m.dtype==bool and m.shape==(128,128)
 return int(policy.regions(m)[1][1:].max(initial=0))
def flag(m):return int(component(m)>=8)
def assess(im,a,c,b,n):
 x=previous.predict(im,a,c,b,n)
 return {k:x[k] for k in ctrl}
def exposure():
 rr=read(root/'Training/logs/roster.csv')
 assert len(rr)==len({r['id'] for r in rr})==len({r['sha'] for r in rr})==507
 fit=[r for r in rr if r['role']=='fit'];dev=[r for r in rr if r['role']=='dev']
 assert len(fit)==439 and len(dev)==68
 assert not {r['fold_group'] for r in fit}&{r['fold_group'] for r in dev}
 history=read(prior/'Training/logs/train.csv')
 assert {r['sha'] for r in rr if r['original_dev']=='0'}=={r['sha'] for r in history}
 sets={role:{r['sha'] for r in q} for role,q in [('fit',fit),('dev',dev),('masks',data('benchmark')[0])]}
 sets['screen']={sha(out/'02_Sources/JournalData'/r['path']) for r in data('screen')[0]}
 sets['external']={r['sha256'] for r in read(out/'12_Augmentation/Healthy/validation.csv')}
 assert [len(v) for v in sets.values()]==[439,68,48,894,23]
 assert not any(q&r for g,q in sets.items() for h,r in sets.items() if g<h)
 summary=[]
 for role in ('fit','dev'):
  for src in sorted({r['source'] for r in rr if r['role']==role}):
   for k in sorted({r['kind'] for r in rr if r['source']==src and r['role']==role}):
    block=[r for r in rr if r['role']==role and r['source']==src and r['kind']==k]
    count=lambda key:sum(int(q[key] or 0) for q in block)
    summary.append(dict(role=role,source=src,kind=k,n=len(block),previous_A_fit=count('seen_in_A_fit'),previous_B_fit=len(block)-count('original_dev'),previous_development=count('original_dev'),small=count('small'),tiny=count('tiny'),zoom_size=sum(min(int(q['width']),int(q['height']))>=1024 for q in block)))
 savecsv(here/'exposure.csv',summary)
 writejson(here/'overlap.json',dict(counts={k:len(v) for k,v in sets.items()},exact_file_matches=0,fold_overlap=0,training_hash=sha(root/'Training/logs/roster.csv')))
def anchors():
 tic=time.monotonic()
 exposure()
 records=[];photos=[]
 (here/'Masks').mkdir(exist_ok=True)
 for group in ['benchmark','screen']:
  ids,a,c,b=openmaps(group);rows,load=data(group)
  if group=='screen':
   audit=read(old/'Audit/decoder_replay.csv')
   assert [q['id'] for q in audit]==ids
  original={}
  if group=='benchmark':
   for n in [128,512]:
    for k in ctrl:
     with np.load(prior/f'Independent/Results/Masks/{k}_{n}.npz') as z:
      assert list(z['ids'])==ids
      original[k,n]=z['pred']
  for j,q in enumerate(rows):
   im=load(q);uid=ids[j]
   if j%200==0:print(group,j,round(time.monotonic()-tic,2),flush=True)
   for n in ([512,128] if group=='benchmark' else [128]):
    result=assess(im,a[j],c[j],b[j],n)
    if group=='benchmark':
     for k,p in result.items():assert np.array_equal(p,original[k,n][j])
   cat=q['label'] if group=='benchmark' else q['source_label']
   source=q['source'] if group=='benchmark' else 'Rifat'
   records.append(dict(group=group,id=uid,source=source,label=cat,width=im.width,height=im.height,eligible=int(min(im.size)>=1024),A_filtered=flag(result[ctrl[0]]),combined=flag(result[ctrl[1]])))
   if group=='screen':
    for k,x in zip(ctrl,('a','combined')):
     m=result[k];f=flag(m)
     assert f==int(audit[j][x+'_native']),uid
     if k=='combined':assert component(m)==int(audit[j]['combined_native_size'])
     photos.append(dict(id=uid,label=cat,model=k,flag=f,largest=component(m),pixels=int(m.sum()),legacy=int(audit[j][x+'_screen'])))
  for (k,n),p in original.items():np.savez_compressed(here/f'Masks/{k}_{n}.npz',ids=ids,pred=p)
 savecsv(here/'inputs.csv',records)
 savecsv(here/'controls.csv',photos)
 assert all(sum(p['flag'] for p in photos if p['label']==lab and p['model']==k)==expected for k,h in zip(ctrl,[114,111]) for lab,expected in [('Healthy',h),('Blast',451)])
 writejson(here/'anchors.json',dict(seconds=time.monotonic()-tic,native_decoder=sha(here/'native.py'),screen=sha(here/'controls.csv'),protocol=sha(here/'protocol.md'),matched_masks=192,these_are_native_flags=True))
if __name__=='__main__':
 exposure()
 while not (cache/'verified.json').exists():time.sleep(5)
 anchors()
