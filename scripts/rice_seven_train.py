"""Run from extracted folder. Only local inputs and official ImageNet weights are used."""
from pathlib import Path
import csv,json,sys,os,numpy as np,torch,torchvision
from PIL import Image
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(4)
torch.manual_seed(71)
torch.use_deterministic_algorithms(True)
root=Path(__file__).resolve().parent
def rows(file):return list(csv.DictReader(open(root/file)))
def dump(name,obj):(root/name).write_text(json.dumps(obj,indent=2))
def tensor(r):
 x=torch.from_numpy(np.array(Image.open(root/'photos'/(r['id']+'.jpg')).convert('RGB'))).permute(2,0,1).float()/255
 return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
def encoder():
 net=torchvision.models.mobilenet_v3_small(weights=None)
 if (root/'encoder.pth').exists():net.features.load_state_dict(torch.load(root/'encoder.pth',map_location='cpu',weights_only=True))
 else:
  net.load_state_dict(torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.get_state_dict(progress=True,check_hash=True))
  torch.save(net.features.state_dict(),root/'encoder.pth')
 return net.features.eval().requires_grad_(False)
def feat(net,x):
 a=[]
 for i,layer in enumerate(net):
  x=layer(x)
  if i in (1,3,8):a.append(F.interpolate(x,size=(48,48),mode='bilinear',align_corners=False))
 return torch.cat(a,1),torch.cat([x.mean((2,3)),x.amax((2,3))],1)
def decoder(dim):
 return nn.Sequential(nn.Conv2d(dim,32,1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.Conv2d(16,1,1))
def seg():
 data=[r for r in rows('seg.csv') if r['split']!='hold']
 n=sum(r['split']=='train' for r in data);assert all(r['split']=='train' for r in data[:n])
 net=encoder()
 x=torch.stack([tensor(r) for r in data])
 y=torch.stack([torch.from_numpy(np.array(Image.open(root/'seg_masks'/(r['id']+'.png')))>127) for r in data])[:,None].float()
 xx=feat(net,torch.cat([x[:n],x[:n].flip(3),x[n:]]))[0]
 yy=torch.cat([y[:n],y[:n].flip(3),y[n:]])
 model=decoder(xx.size(1));opt=torch.optim.AdamW(model.parameters(),lr=.003)
 def predict(x):return F.interpolate(model(x),size=(192,192),mode='bilinear',align_corners=False)
 losses=[]
 for epoch in range(24):
  model.train()
  for j in torch.randperm(n*2).split(8):
   p=predict(xx[j]);t=yy[j];s=p.sigmoid()
   loss=F.binary_cross_entropy_with_logits(p,t,pos_weight=torch.tensor(6.))+1-(2*(s*t).sum()+1)/(s.sum()+t.sum()+1)
   opt.zero_grad();loss.backward();opt.step()
  losses.append(float(loss.detach()))
 model.eval();torch.save(dict(dim=xx.size(1),state=model.state_dict()),root/'segmentation.pt')
 with torch.no_grad():
  pred=predict(xx[2*n:]).sigmoid()>=.5;truth=y[n:].bool()
  tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
  out=dict(train=n,validation=len(data)-n,epochs=24,threshold=.5,tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),last_batch_loss=losses)
  dump('seg_metrics.json',out);print(out)
if __name__=='__main__' and sys.argv[1]=='seg':seg()

def classify():
 data=rows('classification.csv')
 tr=[r for r in data if r['split']=='train'];va=[r for r in data if r['split']=='validation']
 for f in ['sha','group','block','id']:
  assert not {r[f] for r in tr}&{r[f] for r in va}
 classes=sorted({r['category'] for r in tr})
 assert len(classes)==7
 net=encoder()
 def features(rs,train):
  out=[]
  for i in range(0,len(rs),32):
   x=torch.stack([tensor(r) for r in rs[i:i+32]])
   views=[x,x.flip(3)] if train else [x]
   out.append(torch.stack([feat(net,v)[1] for v in views],1).flatten(0,1))
  return torch.cat(out),torch.tensor([classes.index(r['category']) for r in rs]).repeat_interleave(2 if train else 1)
 x,y=features(tr,True);v,t=features(va,False)
 mu=x.mean(0);std=x.std(0).clamp(min=.01);x=(x-mu)/std;v=(v-mu)/std
 model=nn.Linear(x.size(1),7)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
 lossfn=nn.CrossEntropyLoss(weight=1/y.bincount().float(),label_smoothing=.05)
 history=[]
 for epoch in range(16):
  for j in torch.randperm(len(y)).split(64):
   loss=lossfn(model(F.dropout(x[j],.3)),y[j])
   opt.zero_grad();loss.backward();opt.step()
  history.append(float(lossfn(model(x),y).detach()))
 torch.save(dict(classes=classes,mean=mu,std=std,state=model.state_dict()),root/'classifier.pt')
 with torch.no_grad():
  prob=model(v).softmax(1);pred=prob.argmax(1)
  cm=torch.bincount(7*t+pred,minlength=49).reshape(7,7)
  f1=2*cm.diag()/(cm.sum(1)+cm.sum(0))
  stats=dict(classes=classes,train=len(tr),validation=len(va),confusion=cm.tolist(),accuracy=float(cm.diag().sum()/len(t)),macro_f1=float(f1.mean()),epochs=16,training_loss=history)
  dump('classification_metrics.json',stats);print(stats)
  with open(root/'predictions.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow(['id','source_label','predicted','max_softmax'])
   for r,p,s in zip(va,pred,prob):w.writerow([r['id'],r['category'],classes[int(p)],round(float(s.max()),5)])
if __name__=='__main__' and sys.argv[1]=='classify':classify()
