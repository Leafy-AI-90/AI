from check import *
import zipfile,sys,random,ast
from collections import Counter
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
old=out/'12_Augmentation/Healthy'
t=out/'14_Encoder/Training'
prev=out/'13_Hard_Negatives/Training/cache'
oldpool=read(old/'train.csv');extra=read('train.csv');field=read('train_extra.csv')
assert [len(x)for x in (oldpool,extra,field)]==[132,54,32]
assert sha(Path('train.csv').read_bytes())=='f5dd25e50c8625f1371f9edcbf7568a3097d564f1e43e2fc34c9af1101d8b6f5'
assert sha(Path('train_extra.csv').read_bytes())=='ddbf2076af9632d797b420f850a144e935b54eb5256916b22747f8bf48829c97'
healthy=read(t/'logs/healthy.csv');train=read(t/'logs/train.csv')
assert len(train)==445
assert [{k:r[k]for k in extra[0]} for r in healthy]==oldpool+extra
assert [(r['id'],r['sha'],r['kind'])for r in train[:259]]==[(r['id'],r['sha'],r['kind'])for r in read(prev/'train.csv')[:259]]
assert [(r['id'],r['sha'])for r in train[259:]]==[(r['id'],r['sha256'])for r in healthy]
assert all(r['kind']=='Healthy' and r['mark_pixels']==r['clear_pixels']=='0' for r in train[259:])
assert all(sha((out/r['photo']).read_bytes())==r['sha256'] for r in healthy+field)
all_ids={r['id'] for r in train+field};all_sha={r['sha']for r in train}|{r['sha256']for r in field}
assert len(all_ids)==len(all_sha)==477
prot=read(out.parent/'RicePilot/Training/split.csv')
z=zipfile.ZipFile(Path.home()/'Downloads'/'Rice_handoff.zip')
metadata=list(csv.DictReader(io.StringIO(z.read('Rice_handoff/external/masks.csv').decode('utf8-sig'.replace('utf8','utf-8')))))
ss={r['id'] for r in read(out/'05_Benchmark/photo_screen_split.csv') if r['status']=='screen'}
sets={'dev':{r['sha']for r in prot if r['role']=='dev'},'segmentation':{r['sha']for r in prot if r['role']in ('primary','external','challenge')},'quarantine':{r['sha']for r in prot if r['role']=='hold'},'sealed':{r['image_sha256']for r in metadata if r['split']=='test'},'screen':{r['sha256']for r in read(out/'02_Sources/JournalData/images.csv')if r['id']in ss},'Makeni':{r['sha256']for r in read(old/'validation_all_unique.csv')}}
assert list(map(len,sets.values()))==[30,48,10,22,894,86]
assert not set.union(*sets.values())&all_sha
write('split_check.csv',[dict(protected=k,unique=len(v),matched=0)for k,v in sets.items()])
config=json.loads((t/'settings.json').read_text())
assert config['input_manifest_sha']==sha((t/'logs/train.csv').read_bytes())
assert config['new_data_sha']==sha(Path('train.csv').read_bytes())
seed=config['seed'];epochs=config['epochs'];digest=sha
tree=ast.parse((t/'refine.py').read_text(encoding='utf-8-sig'))
parts=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in ('transform','schedule')]
exec(compile(ast.Module(parts,type_ignores=[]),'refine.py','exec'))
exposures=Counter()
for ep,ids,sizes in schedule(train):
 assert all(j<259 for j in ids[:-sizes[-1]]) and all(j>=259 for j in ids[-sizes[-1]:])
 exposures.update((ep,j)for j in ids)
assert all(exposures[ep,j]==1 for ep in range(1,epochs+1)for j in range(445))
canvas=Image.new('RGB',(4*210,6*230),'#0e2837');draw=ImageDraw.Draw(canvas)
for row,j in enumerate([259,287,366,391,406,444]):
 r=train[j];src=Image.open(out/healthy[j-259]['photo']).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
 x={j:torch.from_numpy(np.array(src)).permute(2,0,1)}
 for ep in range(4):
  if ep==0:im=src
  else:
   v,lab,log=transform(ep,j,x,None,None,None,None)
   assert lab is None and 434<=log['span']<=512 and v.shape==(3,512,512) and v.min()>=0 and v.max()<=1
   im=Image.fromarray((v.permute(1,2,0).numpy()*255).round().astype(np.uint8))
  canvas.paste(im.resize((208,208)),(ep*210,row*230))
  draw.text((ep*210+4,row*230+208),r['id']+'  '+('input' if ep==0 else 'epoch '+str(ep)),fill='white')
canvas.save('transform_replay.jpg',quality=93)
print('checked',len(train),len(all_sha),len(exposures),'18 transforms',flush=True)
seed=2407;epochs=1
allrows=train+[dict(id=r['id'],sha=r['sha256'],kind='Healthy')for r in field]
counts=Counter()
for ep,ids,sizes in schedule(allrows):
 assert all(j<259 for j in ids[:-sizes[-1]]) and all(j>=259 for j in ids[-sizes[-1]:])
 counts.update(ids)
assert len(counts)==477 and set(counts.values())=={1}
canvas=Image.new('RGB',(8*188,4*207),'#0e2837');draw=ImageDraw.Draw(canvas)
for i,r in enumerate(field):
 im=ImageOps.exif_transpose(Image.open(out/r['photo'])).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
 j=445+i
 v,lab,log=transform(1,j,{j:torch.from_numpy(np.array(im)).permute(2,0,1)},None,None,None,None)
 assert lab is None and 434<=log['span']<=512 and v.shape==(3,512,512) and v.min()>=0 and v.max()<=1
 im=Image.fromarray((v.permute(1,2,0).numpy()*255).round().astype(np.uint8))
 a=i%8*188;b=i//8*207
 canvas.paste(im.resize((186,186)),(a,b));draw.text((a+4,b+186),r['id'],fill='white')
canvas.save('extra_replay.jpg',quality=93)
print('secondary schedule',len(counts),'32 field transforms')
