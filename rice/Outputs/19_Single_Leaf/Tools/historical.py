from reference import *
from collections import Counter
from urllib.parse import quote
from zipfile import ZipFile
from PIL import ImageOps
import io,re
dest=r/'Historical'
tools=r/'Tools'
for path in ['Photos','Thumbs']:(dest/path).mkdir(parents=True,exist_ok=True)
models={'A512':'09_Reviewed/Training/res512/training.csv','C256':'09_Reviewed/Training/res256/training.csv','R10':'10_Round2/Training/training.csv','E':'12_Augmentation/Training/E/exposures.csv','HN':'13_Hard_Negatives/Training/logs/exposures.csv','FT':'14_Encoder/Training/logs/train.csv','FTplus':'14_Encoder/Training/FTplus/logs/train.csv','B':'15_Boundaries/Training/logs/train.csv','M':'17_Multiscale/Training/logs/exposures.csv'}
fit={k:{q['id'] for q in csvread(o/path)} for k,path in models.items()}
assert fit['B']==fit['FTplus'] and len(fit['B'])==477
print('Training pools', {k:len(v) for k,v in fit.items()})
byid={q['id']:q for q in csvread(train/'logs/roster.csv') if q['id'] in fit['B']}
assert set(byid)==fit['B']
assert fit['M']=={q['id'] for q in byid.values() if q['role']=='fit'}
paired={q['id']:q for q in csvread(o/'04_Models/encoder/training.csv')}
masks={q['id']:q for q in csvread(o/'10_Round2/approved.csv')}
healthy={q['id']:q for q in csvread(o/'15_Boundaries/Training/logs/healthy.csv')}
assert set(healthy)|set(paired)|set(masks)==fit['B']
assert len(healthy)==218
kinds={'Blast':'Blast mask','Brownspot':'Brown spot mask','Healthy':'Healthy label','approved':'Partial annotation'}
photos=[]
archive=ZipFile(Path.home()/'Downloads/Rice_handoff.zip')
for i,q in enumerate(sorted(byid.values(),key=lambda q:(['Healthy','approved','Blast','Brownspot'].index(q['kind']),q['source'],q['id']))):
 uid=q['id']
 if uid in paired:
  path='Rice_handoff/'+paired[uid]['photo'];blob=archive.read(path)
 else:
  path=(healthy if uid in healthy else masks)[uid]['photo'];blob=(o/path).read_bytes()
 assert hashlib.sha256(blob).hexdigest()==q['sha']
 im=ImageOps.exif_transpose(Image.open(io.BytesIO(blob))).convert('RGB')
 assert im.size==(int(q['width']),int(q['height']))
 stem=q['index'].zfill(3)
 t=dest/'Thumbs'/(stem+'.jpg')
 full=dest/'Photos'/(stem+'.jpg')
 if not full.exists():
  im.thumbnail((1500,1500),Image.Resampling.LANCZOS);im.save(full,quality=94)
 if not t.exists():
  im.thumbnail((190,190),Image.Resampling.LANCZOS);im.save(t,quality=88)
 used=[k for k,ids in fit.items() if uid in ids]
 j={'round1_fit':int(uid in masks and uid in fit['A512']),'id':uid,'sha256':q['sha'],'source':q['source'],'kind':kinds[q['kind']],'width':q['width'],'height':q['height'],'index':q['index'],'path':path,'models':', '.join(used),'M_role':q['role'],'A_fit':int(uid in fit['A512']),'annotation':masks[uid]['approval'] if uid in masks else 'No review decision in annotation ledger','link':'Photos/'+full.name,'thumb':'Thumbs/'+t.name}
 photos.append(j)
 if i%100==99:print('Originals verified',i+1,flush=True)
write(dest/'roster.csv',photos)
print('Totals',len(photos),Counter(q['kind'] for q in photos),Counter((q['kind'],q['M_role']) for q in photos))
write(dest/'models.csv',[dict(model=k,fit_photos=len(fit[k]),ledger=path) for k,path in models.items()])

