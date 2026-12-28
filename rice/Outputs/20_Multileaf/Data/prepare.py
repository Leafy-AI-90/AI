from pathlib import Path
from collections import Counter,defaultdict
import io,csv,zipfile,numpy as np,hashlib,re,json
from PIL import Image,ImageOps,ImageDraw
from concurrent.futures import ThreadPoolExecutor
o=Path('Outputs');root=o/'20_Multileaf/Reproduced_Data';r=o/'19_Single_Leaf';prev=o/'18_Healthy_Review';z=r/'Zenodo21140529'
root.mkdir(parents=True,exist_ok=False)
def read(p):
 with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def write(p,rows):
 with (root/p).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
sfile=z/'IoT-RiceMobileNet-v1.0.0.zip'
assert sha(sfile.read_bytes())=='a98b01408f6162d1b49d6d372561c9586536a97e849aede33c7675cfbec90fb2'
archive=zipfile.ZipFile(sfile)
healthy={r0['member']:r0 for r0 in read(z/'manifest.csv')}
zen=read(z/'all_photos.csv')
ids={};names={}
for num,q in enumerate(zen):
 c=q['source_label']
 if c not in ('healthy','leaf_blast'):continue
 i=int(re.search(r'\((\d+)\)',q['member'])[1]);id=('Z'if c=='healthy'else'B')+f'{i:03}'
 ids[id]=num;names[num]=id
def raw(id):
 row=zen[ids[id]]
 b=archive.read(row['member'])
 assert sha(b)==row['sha256']
 return b
def image(id):return ImageOps.exif_transpose(Image.open(io.BytesIO(raw(id)))).convert('RGB')
def sheet(request,name,n=120,cols=10):
 im=Image.new("RGB",(n*cols,(n+20)*((len(request)+cols-1)//cols)),'#ecefea')
 draw=ImageDraw.Draw(im)
 for j,id in enumerate(request):
  img=image(id)
  img.thumbnail((n,n));x=j%cols*n;y=j//cols*(n+20)
  im.paste(img,(x,y));draw.text((x,y+n),id,fill='black')
 im.save(root/name,quality=91)

def prep_thumb(path):
 with Image.open(path)as im:
  im.draft('RGB',(64,64))
  return np.asarray(ImageOps.exif_transpose(im).convert('L').resize((24,24),Image.Resampling.BILINEAR),dtype='float32')
def d4(z):
 for k in range(4):
  w=np.rot90(z,k,(1,2));yield w;yield w[:,:,::-1]
def norm(x):
 x=x.reshape((len(x),-1)).astype('float32');x-=x.mean(1,keepdims=True)
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
def score(x,y):
 y=norm(y)
 return np.maximum.reduce([norm(q)@y.T for q in d4(x)])
def prior_run():
 protected=np.load(prev/'Audit/protected.npz',allow_pickle=False)
 old=read(prev/'manifest.csv');single=read(r/'Style_manifest.csv')
 refs= [(q['id'],prev/q['path'])for q in old]+[(q['id'],r/q['path'])for q in single]
 with ThreadPoolExecutor(5)as ex:
  extra=np.stack(list(ex.map(prep_thumb,[p for k,p in refs])))
 nn=sorted(ids)
 X=np.stack([prep_thumb(io.BytesIO(raw(k)))for k in nn])
 a=score(X,protected['vec'])
 b=score(X,extra)
 c=score(X,X)
 d=np.load(r/'Exposure/pool.npz',allow_pickle=False)['Z'][[ids[k]for k in nn]]
 e=score(d,d)
 s=np.column_stack([np.load(r/'Exposure'/f'{p}.npz',allow_pickle=False)['s']for p in ('pool','eval48','eval894')])
 ps=np.load(r/'Exposure/patches.npy')
 scores=np.maximum(c,e)
 names=[k for k,p in refs]
 np.savez(root/'verification.npz',extra=extra,names=names,X=X,nn=nn,prior=a,new=b,internal=scores)
 rec=[]
 prevhash={q['sha256']for q in read(prev/'Audit/protected.csv')+old+single}
 for j,k in enumerate(nn):
  i=ids[k]
  data=zen[i]
  result=dict(id=k,member=data['member'],sha256=data['sha256'],known_hash=int(data['sha256']in prevhash),protected_match=protected['names'][a[j].argmax()],protected_corr=round(float(a[j].max()),6),gallery_match=names[b[j].argmax()],gallery_corr=round(float(b[j].max()),6),trainingdev_corr=round(float(s[i,:507].max()),6),eval_corr=round(float(s[i,507:].max()),6),patch_corr=round(float(ps[i].max()),6),related=' '.join(f'{nn[x]}:{scores[j,x]:.3f}'for x in np.where(scores[j]>.68)[0]if x!=j))
  rec.append(result)
 write('crosschecks.csv',rec)
prior_run()

T={34:'H-yellow',54:'H-broad',55:'H-water',56:'H-thin',57:'H-sunlit',58:'H-broad',59:'H-paddy',60:'H-clump',61:'H-cross',66:'H-low',71:'H-wet',72:'H-lane',73:'H-wet',78:'H-clump',85:'H-distance'}
V={87:'V-upright',89:'V-upright',93:'V-pale',94:'V-overhead',97:'V-pale',98:'V-grass',101:'V-dense',102:'V-dense',104:'V-sky',106:'V-dark',108:'V-dark'}
P={0:'P-sun',1:'P-cross',2:'P-sun',3:'P-wide',4:'P-sun',6:'P-sun',7:'P-sun',10:'P-long',11:'P-long',12:'P-sun',13:'P-panicle',15:'P-bend',17:'P-sun',18:'P-sun',19:'P-sun',21:'P-cross',24:'P-sun'}
kept={f'Z{i:03}':('train',g) for i,g in T.items()}|{f'Z{i:03}':('eval_healthy',g)for i,g in V.items()}|{f'B{i:03}':('eval_blast',g)for i,g in P.items()}
ref=np.load(root/'verification.npz')
nn=list(ref['nn'])
idx=[nn.index(k)for k in kept]

checks={q['id']:q for q in read(root/'crosschecks.csv')}
manifest=[];exclusions=[]
for id,(split,group) in kept.items():
 q=checks[id];data=raw(id);img=image(id)
 assert img.size==(480,640) and not int(q['known_hash'])
 assert max(float(q[k])for k in ('protected_corr','gallery_corr','trainingdev_corr','eval_corr','patch_corr'))<.88
 label=zen[ids[id]]['source_label']
 assert label==('leaf_blast' if split=='eval_blast' else 'healthy')
 path='images/'+id+'.jpg'
 (root/path).parent.mkdir(exist_ok=True)
 (root/path).write_bytes(data)
 manifest.append(dict(id=id,split=split,label=label,path=path,sha256=sha(data),group=group,member=q['member'],notes='Source label only. No masks or individual user decision.',rgb_sha256=sha(img.tobytes()),archive_index=int(id[1:]),width=img.width,height=img.height,source_url='https://doi.org/10.5281/zenodo.21140529',individual_user_review='unrecorded'))
assert len(manifest)==len({r0['sha256'] for r0 in manifest})==len({r0['rgb_sha256'] for r0 in manifest})
assert all(len({q['split']for q in manifest if q['group']==g})==1 for g in set(row['group']for row in manifest))
for id in sorted(ids):
 if id in kept:continue
 q=checks[id];zenrow=zen[ids[id]]
 if id.startswith('Z'):
  if float(q['gallery_corr'])>.99:reason='Rejected gallery near-copy of '+q['gallery_match']
  elif id=='Z032':reason='Conservative hold for possible related view F0154'
  elif id in ['Z063','Z069','Z092']:reason='Paddy disease scene concern or imprecise source label'
  elif id in ['Z079','Z080','Z082','Z103','Z064','Z067','Z070','Z074','Z075','Z076','Z077','Z081','Z083','Z084','Z086','Z088','Z090','Z095','Z096','Z100','Z105','Z107','Z109']:reason='Related or repeated view, or visually redundant within a group'
  else:reason='Uncertain framing, detail or leaf marks'
 else:
  if max(float(q[x])for x in ['protected_corr','trainingdev_corr','eval_corr','patch_corr'])>.90:reason='Prior project or protected-source overlap risk'
  elif int(id[1:])>=28:reason='Excluded close-up or archive block with previous project overlap'
  else:reason='Potential similar scene, repeated view or low visibility'
 exclusions.append(dict(id=id,member=zenrow['member'],sha256=zenrow['sha256'],label=zenrow['source_label'],reason=reason,closest_gallery_id=q['gallery_match'],gallery_corr=q['gallery_corr']))
print(len(manifest),Counter(r['split']for r in manifest),len(exclusions),sum(e['reason'].startswith('Rejected')for e in exclusions))
write('exclusions.csv',exclusions)
write('manifest.csv',manifest)
print('freeze',sha((root/'manifest.csv').read_bytes()))
manifest=read(root/'manifest.csv')
assert sha((root/'manifest.csv').read_bytes())=='3c1f29b95d6e15ae346b40531860ae1eeed770ca08231b81e7d5e4e29af4c34a'
assert len(kept)==len(manifest)
from collections import Counter
print({k:len(set(i['group'] for i in manifest if i['split']==k))for k in ('train','eval_healthy','eval_blast')})
def band(a,col,cols,y0=0):
 return (a%cols*col,y0+a//cols*(col+30))
def contact(parts,cols,n,name,title):
 W=cols*n+30
 H=50+sum(45+(n+30)*((len([i for i in manifest if i['split']==sp])+cols-1)//cols)for sp,caption in parts)
 im=Image.new('RGB',(W,H),'#f3f5f0');dr=ImageDraw.Draw(im)
 from PIL import ImageFont
 def font(size):return ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',size)
 dr.text((16,5),title,font=font(24),fill='#153a2e')
 base=50
 for split,caption in parts:
  group=[q for q in manifest if q['split']==split]
  dr.rectangle([12,base,W-12,base+32],fill='#185846' if split=='train'else'#314e66')
  dr.text((18,base+2),caption,font=font(18),fill='white')
  for j,q in enumerate(group):
   x,y=band(j,n,cols,base+38)
   photo=image(q['id'])
   assert sha((root/q['path']).read_bytes())==q['sha256']
   photo.thumbnail((n,n))
   im.paste(photo,(x+15+(n-photo.width)//2,y))
   dr.text((x+20,y+n),q['id']+'   '+q['group'],fill='#173b32',font=font(14))
  base+=45+(n+30)*((len(group)+cols-1)//cols)
 im.save(root/name,quality=94)
contact([('train','Training    /    15 healthy-labeled photos'),('eval_healthy','Held out    /    11 healthy-labeled photos')],5,232,'Healthy.jpg','Healthy class    /    complete Zenodo experiment inputs')
contact([('eval_blast','Held out only    /    17 leaf blast–labeled photos')],5,250,'Blast.jpg','Multi-leaf challenge    /    no training use')
checks={q['id']:q for q in read(root/'crosschecks.csv')}
groups=ref['internal'][np.ix_(idx,idx)]
print('max cross',max((groups[i,j],m['id'],n['id'])for i,m in enumerate(manifest)for j,n in enumerate(manifest)if m['split']!=n['split']))
for k in ['protected_corr','gallery_corr','trainingdev_corr','eval_corr','patch_corr']:
 print(k,max((checks[q['id']][k],q['id'])for q in manifest))
allref={q['id']:prev/q['path']for q in read(prev/'manifest.csv')}|{q['id']:r/q['path']for q in read(r/'Style_manifest.csv')}
n=112
out=Image.new('RGB',(n*10,9*(n+22)),'#eeeeee');dr=ImageDraw.Draw(out)
for j,q in enumerate(manifest):
 row=checks[q['id']];k=row['gallery_match']
 x=(j%5)*2*n;y=(j//5)*(n+22)
 im=image(q['id']);p=Image.open(allref[k]);p.draft('RGB',(135,135));p=ImageOps.exif_transpose(p).convert('RGB')
 for h,photo in enumerate([im,p]):
  photo.thumbnail((n,n));out.paste(photo,(x+h*n,y))
 dr.text((x,y+n),f'{q["id"]} | {k}  {row["gallery_corr"]}',fill='black')
out.save(root/'nearest.jpg',quality=92)

def hbits(D):
 n=24
 kern=np.cos(np.pi/n*np.arange(8)[:,None]*(np.arange(n)[None,:]+.5))
 x=(kern@D.reshape((-1,24,24))@kern.T).reshape(-1,64)[:,1:]
 return np.packbits(x>np.median(x,axis=1,keepdims=True),axis=1)
def ham(A,B):
 lut=np.array([int(i).bit_count()for i in range(256)],dtype=np.uint8)
 return lut[np.bitwise_xor(A[:,None,:],B[None,:,:])].sum(axis=2)
X=ref['X'][idx]
v=np.load(prev/'Audit/protected.npz')
neigh=hbits(np.concatenate([v['vec'].reshape(-1,24,24),ref['extra']]))
hammax=np.minimum.reduce([ham(hbits(u),neigh) for u in d4(X)])
print('min hamming',hammax.min(),np.unravel_index(np.argmin(hammax),hammax.shape))
manifest=read(root/'manifest.csv')
allmatched=read(r/'Exposure/matches.csv')
matched={q['member'] for q in allmatched}
checks={q['id']:q for q in read(root/'crosschecks.csv')}
excluded={q['id']:q for q in read(root/'exclusions.csv')}
prior18=read(prev/'manifest.csv')

seen={}
counts=Counter()
reg=[]
for k in sorted(ids):
 q=checks[k];row=zen[ids[k]]
 h=row['sha256'];dup=seen.get(h,'')
 seen.setdefault(h,k)
 hist=[s for s in allmatched if s['member']==q['member']]
 matched_ids='|'.join(s['id']for s in hist)
 if k in kept:cat=kept[k][0]
 elif k.startswith('Z'):
  if float(q['gallery_corr'])>.99:cat='01_rejected_near_copy'
  elif k=='Z032':cat='02_related_view_uncertain'
  elif k in ['Z063','Z069','Z092']:cat='03_ambiguous'
  elif dup:cat='04_repeated_bytes'
  elif k in ['Z064','Z103','Z067']:cat='05_high_resemblance'
  elif 'related' in excluded[k]['reason'].lower():cat='06_redundant'
  else:cat='07_uncertain'
 elif hist:cat='08_verified_historical_match'
 elif excluded[k]['reason'].startswith('Prior'):cat='09_prior_similarity_screen'
 elif int(k[1:])>=28:cat='10_archive_block_hold'
 else:cat='11_review_exclusion'
 counts[cat]+=1
 reg.append(dict(id=k,member=q['member'],sha256=h,category=cat,group=kept.get(k,('',''))[1],duplicate_of=dup,review=e if (e:=excluded.get(k,{}).get('reason','')) else 'Source label only',confirmed_project_links=matched_ids,matched_fit_ids='|'.join(s['id']for s in hist if s['B']=='1'),matched_evaluation_ids='|'.join(s['id']for s in hist if s['Eval48']=='1'),matched_dev_ids='|'.join(s['id']for s in hist if s['Mdev']=='1'),gallery_id=q['gallery_match'],gallery_corr=q['gallery_corr'],protected_id=q['protected_match'],protected_corr=q['protected_corr'],minimum_phash_distance=int(hammax[list(kept).index(k)].min())if k in kept else ''))
print('counts',counts)
print('rejected dupids',len(set(t['gallery_id']for t in reg if t['category']=='01_rejected_near_copy')),len(set(t['sha256']for t in reg if t['category']=='01_rejected_near_copy')))
print('dupes',[(t['id'],t['duplicate_of']) for t in reg if t['duplicate_of']])
print('weak unmatched',[(t['id'],t['protected_corr'])for t in reg if t['category']=='09_prior_similarity_screen'and float(t['protected_corr'])<.99])
print('confirmed blast',[(t['id'],t['confirmed_project_links'])for t in reg if t['category']=='08_verified_historical_match'])
print('unmatched',[(t['id'],t['category'])for t in reg if t['category'] in ['07_uncertain','05_high_resemblance']])
write('registry.csv',reg)

Z=np.load(r/'Exposure/pool.npz')['Z']
s=score(Z[[ids[k]for k in kept]],Z)
A=np.array([ids[k]for k in kept])
s[np.arange(len(A)),A]=-1
print('nearest new to any zip other over .84',[(list(kept)[i],zen[j]['member'],float(s[i,j]))for i,j in zip(*np.where(s>.84))])
for name in ['Leafy_review_decisions.csv','Leafy_review_round2.csv']:
 f=Path.home()/'Downloads'/name
 if f.exists():
  vals=read(f)
  print(name,len(vals),set(q['id']for q in vals)&set(kept))
  print(Counter(r['decision']for r in vals))
  print([(row['id'],row['decision'])for row in vals if row['id'] in ['BD0402','BD0421','BD0613','BD0673','BD0939','Hasan0176','Hasan0177','Hasan0181']])
X=ref['X'][idx]
Y=ref['extra']
M=np.zeros((len(X),len(Y)))
for dy in range(-2,3):
 for dx in range(-2,3):
  M=np.maximum(M,norm(X[:,2:22,2:22])@norm(Y[:,2+dy:22+dy,2+dx:22+dx]).T)
print('max shifted',M.max())

ref.close()
v.close()
archive.close()
