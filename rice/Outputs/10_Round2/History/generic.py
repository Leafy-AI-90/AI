"""Offline reconstruction of archived generic MobileNetV3-Large Pyramid evaluation, no torchvision dependency."""
from baselines import *
from types import SimpleNamespace
d=ds()
wt=d.read('runs/rice_pyramid/spot.pt')
settings=json.loads(d.read('runs/rice_pyramid/model.json'))
assert digest(wt)==settings['checkpoint']
st=torch.load(io.BytesIO(wt),map_location='cpu',weights_only=True)
def conv(i,o,k=3):
 return nn.Sequential(nn.Conv2d(i,o,k,padding=k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Pyramid(nn.Module):
 def __init__(self):
  super().__init__()
  self.project=nn.ModuleList(conv(i,16,1) for i in [76,24,40,112,160])
  self.head=nn.Sequential(conv(80,40,1),conv(40,32),nn.Dropout2d(.08),nn.Conv2d(32,16,1),nn.PixelShuffle(4))
 def forward(self,feats):
  maps=[F.pixel_unshuffle(feats[0],2),*feats[1:]]
  return self.head(torch.cat([F.interpolate(p(x),size=maps[0].shape[-2:],mode='bilinear',align_corners=False) for p,x in zip(self.project,maps,strict=True)],1))
def features(e,h,x):
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 x=x.contiguous(memory_format=torch.channels_last);z=F.avg_pool2d(x,2);ans=[]
 def layer(x,name,act=None,stride=1):
  w=e[name+'.0.weight'];v=name+'.1.'
  x=F.conv2d(x,w,stride=stride,padding=w.shape[-1]//2,groups=x.shape[1]//w.shape[1])
  x=F.batch_norm(x,e[v+'running_mean'],e[v+'running_var'],e[v+'weight'],e[v+'bias'],training=False,eps=.001)
  return act(x) if act else x
 x=layer(x,'0',F.hardswish,2)
 for i in range(1,16):
  inp=x;act=F.relu if i<=6 else F.hardswish
  name=f'{i}.block.';j=0
  if i!=1:x=layer(x,name+'0',act);j=1
  x=layer(x,name+str(j),act,2 if i in [2,4,7,13] else 1);j+=1
  k=name+str(j)+'.fc'
  if k+'1.weight' in e:
   a=F.relu(F.conv2d(F.adaptive_avg_pool2d(x,1),e[k+'1.weight'],e[k+'1.bias']))
   x=x*F.hardsigmoid(F.conv2d(a,e[k+'2.weight'],e[k+'2.bias']));j+=1
  x=layer(x,name+str(j))
  if x.shape==inp.shape:x=x+inp
  if i in [1,3,6,12,15]:ans.append(torch.cat([x,z],1) if i==1 else x)
 return h(ans).sigmoid()
def loader_mobile(tag):
 h=Pyramid();h.load_state_dict(st['decoder'])
 return st['encoder'],h.eval().to(memory_format=torch.channels_last),settings['validation']['threshold'],256
ev.model=loader_mobile;ev.forward=features
ev.score('mobile_generic')
ref={}
for part in ['rice_compare','rice_challenge']:
 for r in d.csv('runs/'+part+'/per_photo.csv'):
  if r['method']=='Pyramid' and r['grid']=='128':ref[r['pair']]=r
for r in d.csv('external/validation.csv'):
 if r['id']!='pooled':ref[r['id']]=r
assert len(ref)==48
cases=read(here/'mobile_generic_per_photo.csv')
delta=[(r['id'],k,int(r[k])-int(ref[r['id']][k])) for r in cases if r['grid']=='128' for k in ['tp','fp','fn','tn'] if int(r[k])!=int(ref[r['id']][k])]
print('count discrepancies',len(delta),delta[:10],flush=True)
assert not delta
if 'screen' in sys.argv: ev.screen('mobile_generic')

