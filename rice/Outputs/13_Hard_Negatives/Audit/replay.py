from data_audit import *
from verifier import filter_mask
import time
from scipy.ndimage import binary_closing
def filtered(p):
 ids,n=label(binary_closing(np.pad(p>=.9,1),np.ones((3,3)))[1:-1,1:-1],np.ones((3,3)))
 count=np.bincount(ids.ravel(),minlength=n+1)
 return (ids>0)&(count[ids]>=8)
def alerted(x):
 ids,n=label(x,np.ones((3,3)))
 return np.bincount(ids.ravel(),minlength=n+1)[1:].max(initial=0)>=8
train,dev,image=setup();rows=[]
z=zipfile.ZipFile(Path.home()/'Downloads'/'Rice_handoff.zip')
masks={r['id']:r['mask'] for r in read(out.parent/'RicePilot/Training/split.csv') if r['role']=='dev'}
for split,rs in [('train',train),('dev',dev)]:
 pred=load(split+'_teacher');y=load('targets' if split=='train' else 'dev_y')
 assert json.loads((cache/(split+'_ready.json')).read_text())['encoder_sha']==sha(out/'12_Augmentation/Training/A/model.safetensors')
 for j,r in enumerate(rs):
  im=image(r)
  assert np.isfinite(pred[j]).all() and pred[j].min()>=0 and pred[j].max()<=1
  positive=r['kind'] in ('approved','Blast')
  if split=='dev':
   ref=Image.open(io.BytesIO(z.read('Rice_handoff/'+masks[r['id']]))).convert('L')
   ref=np.asarray(ref.resize((512,512),Image.Resampling.NEAREST))>127
   smallref=np.squeeze(y[j])>.5
  else:
   ref=y[j].astype(bool);smallref=pool(ref)
  q=proj(pred[j]);m=q>=.9;large=filtered(pred[j])
  st=time.perf_counter();new=filter_mask(im,m,q);dt=1e3*(time.perf_counter()-st)
  full=filter_mask(im,m,q,large)
  assert not np.any(new&~m) and not np.any(full&~large)
  lost128=int((m&~new&smallref).sum()) if positive else 0
  lost512=int((large&~full&ref).sum()) if positive else 0
  cl,n=label(ref,np.ones((3,3)));counts=np.bincount(cl.ravel(),minlength=n+1)
  keep=np.unique(cl[large]);keep=keep[keep>0]
  rows.append(dict(split=split,id=r['id'],kind=r['kind'],before=int(alerted(m)),after=int(alerted(new)),eliminated=int((m&~new).sum()),lost_mark128=lost128,lost_mark512=lost512,small_touched=int(sum(counts[keep]<512)) if positive else 0,tiny_touched=int(sum(counts[keep]<=64)) if positive else 0,ms=dt))
save('guard_replay.csv',rows)
for k in sorted({(r['split'],r['kind'])for r in rows}):
 q=[r for r in rows if (r['split'],r['kind'])==k]
 print(k,len(q),[sum(r[p] for r in q)for p in ('before','after','eliminated','lost_mark128','lost_mark512','small_touched','tiny_touched')])
print(np.percentile([r['ms']for r in rows],[50,95]))
print('OOF',(Counter((r['kind'],float(r['cross'])<.010900466248547298)for r in read('scores.csv')if r['split']=='train')))
