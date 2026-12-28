"""Source, round 18 and protected reference comparisons. No new model or health labels."""
from sheets import *
import numpy as np
from scipy.fft import dctn

def thumb(data):
 im=Image.open(io.BytesIO(data))
 im.draft("RGB",(64,64))
 v=np.asarray(ImageOps.exif_transpose(im).convert('L').resize((24,24),Image.Resampling.BILINEAR),np.float32).flatten()
 v-=v.mean()
 return v/max(1.,np.linalg.norm(v))
def bits(v):
 a=dctn(v.reshape(-1,24,24),axes=(1,2),norm='ortho')[:,:8,:8].reshape(-1,64)[:,1:]
 return np.where(a>np.median(a,axis=1,keepdims=True),1.,-1.).astype(np.float32)
def compare(v,refs):
 a=v.reshape(-1,24,24)
 rb=bits(refs)
 corr=np.full((len(v),len(refs)),-1.,np.float32)
 dist=np.full_like(corr,64)
 for var in (a,a[:,::-1]):
  for k in range(4):
   x=np.rot90(var,k,(1,2)).reshape(len(v),-1)
   np.maximum(corr,x@refs.T,out=corr)
   np.minimum(dist,(63-bits(x)@rb.T)/2,out=dist)
 return corr,dist

def main():
 rows=read('members.csv')
 git=prior/'Archives/evidence'
 tree={i['path']:i for i in json.loads((git/'v1.json').read_text())['files']}
 audit=prior/'Audit'
 protected={i['sha256']:i['pools'] for i in read(audit/'protected.csv')}
 checks=read(audit/'checks.csv')
 by_sha={i['sha256']:i for i in checks if i['id'].startswith('A')}
 aliases={i['member']:i['related'] for i in read(git/'omitted.csv')}
 source={i['member']:i['id'] for i in read(git/'integrity.csv')}
 field={i['archive_id']:i for i in read(prior/'Field/archive_overlap.csv')}
 full={i['archive_id']:i for i in read(prior/'Field/archive_all_classes.csv')}
 gallery={i['id'] for i in read(prior/'manifest.csv')}
 refs=np.load(audit/'protected.npz',allow_pickle=False)
 print('prior',len(protected),len(refs['vec']))
 selected=read(prior/'Field/candidates.csv')
 lookup={i['sha256']:i['id'] for i in checks if i['id'] in gallery}
 fvec=np.stack([thumb((prior/'Field'/f['path']).read_bytes()) for f in selected])
 seen={};v=[]
 with zipfile.ZipFile(zpath) as z:
  for r in rows:
   name='images/healthy/'+Path(r['member']).name
   data=z.read(r['member'])
   v.append(thumb(data))
   entry=tree[name]
   old=(git/(entry['sha']+'.blob')).read_bytes()
   assert data==old and sha(data)==r['sha256']
   dup=seen.setdefault(r['sha256'],r['id'])
   m=by_sha.get(r['sha256'])
   aid=m['id'] if m else source[aliases[name]]
   if m:assert m['rgb_hash']==r['rgb_sha256']
   rec=field[aid]
   r.update(github_tag_bytes_equal=True,github_blob=entry['sha'],identical_to=dup if dup!=r['id'] else '',
            audit18_id=aid,audit18_match='same bytes' if m else 'near copy only',audit18_status=(m['status'] if m else 'screened out'),
            prior_gallery_exact=lookup.get(r['sha256'],''),protected_exact=protected.get(r['sha256'],''),
            field_match_18=rec['field_id'] if m and float(rec['full_rgb_correlation'])>=.99 else '',
            paddy_name=rec['paddy_doctor_name'] if m and float(rec['full_rgb_correlation'])>=.99 else '',
            nearest_disease_corr_18=full[aid]['nearest_disease_corr'] if m else '',
            nearest_disease_18=full[aid]['nearest_disease_id'] if m else '')
 pc,pd=compare(np.stack(v),refs['vec'])
 fc,fd=compare(np.stack(v),fvec)
 for i,r in enumerate(rows):
  j=fc[i].argmax()
  r.update(nearest_protected=refs['names'][pc[i].argmax()],prior_corr=round(float(pc[i].max()),6),
           prior_min_phash=int(pd[i].min()),prior_flag=bool(pc[i].max()>=.9 or pd[i].min()<=5),
           nearest_field=selected[j]['id'],field_corr=round(float(fc[i,j]),6),field_min_phash=int(fd[i].min()),
           field_in_round18=selected[j]['id'] in gallery,source_url='https://zenodo.org/records/21140529')
 write('comparison.csv',rows)
 for key in ['identical_to','prior_gallery_exact','field_match_18','prior_flag','protected_exact']:
  print(key,sum(bool(r[key]) for r in rows),len({r['sha256'] for r in rows if r[key]}))
 print('field',[(r['id'],r['nearest_field'],r['field_corr']) for r in rows if r['field_corr']>=.9 and not r['field_match_18']])
 print('field prior gallery',sum(r['field_in_round18'] and r['field_corr']>=.99 for r in rows))
 print('photo count',len(seen),len(set(r['rgb_sha256'] for r in rows)))
if __name__=='__main__':main()
