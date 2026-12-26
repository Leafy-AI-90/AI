from extract import *
from torch import nn
import torch.nn.functional as F
import json
torch.set_num_threads(4)
@torch.no_grad()
def encode(net,ims):
 x=batch(ims);out=[x]
 for i,l in enumerate(net):
  x=l(x)
  if i in (0,1,2,4,6,8,10):out.append(x)
  if i==10:break
 return torch.cat([F.interpolate(t,(64,64),mode='bilinear',align_corners=False) for t in out],1)
def decoder(n):
 return nn.Sequential(nn.BatchNorm2d(n),nn.Conv2d(n,48,1),nn.BatchNorm2d(48),nn.ReLU(),nn.Conv2d(48,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,2,1),nn.Upsample(size=(192,192),mode='bilinear',align_corners=False))
def fraction(p):
 l,s=p
 return 100*int((l&s).sum())/int(l.sum()) if l.any() else None
def infer(ims):
 net=network('mobile')[0];x=encode(net,ims);d=decoder(x.size(1));d.load_state_dict(torch.load('area.pt',map_location='cpu',weights_only=True));return d.eval()(x).detach()>0
if __name__=='__main__':
 torch.manual_seed(42)
 R=read('area.csv');I=np.stack([np.array(Image.open('photos/'+r['id']+'.jpg')) for r in R])
 Y=torch.tensor(np.stack([[np.array(Image.open(f+'/'+r['id']+'.png').convert('L'))>127 for f in ('leaves','spots')] for r in R]));Y[:,1]&=Y[:,0]
 n=16;net=network('mobile')[0];X=[];T=[]
 for axes in [(),(1,),(2,),(1,2)]:
  X.append(encode(net,np.flip(I[:n],axes).copy()));T.append(Y[:n].flip([i+1 for i in axes]))
 x=torch.cat(X);t=torch.cat(T).float();d=decoder(x.size(1));opt=torch.optim.AdamW(d.parameters(),lr=.003)
 for epoch in range(32):
  if epoch==24:opt.param_groups[0]['lr']=.0007
  for j in torch.randperm(len(x)).split(8):
   z=d(x[j]);p=z.sigmoid();y=t[j];q=(0,2,3)
   dice=(2*(p*y).sum(q)+1)/((p+y).sum(q)+1)
   loss=F.binary_cross_entropy_with_logits(z,y,pos_weight=torch.tensor([1.,4.])[None,:,None,None])+1-dice.mean()
   opt.zero_grad();loss.backward();opt.step()
 torch.save(d.state_dict(),'area.pt');P=infer(I[n:]);P[:,1]&=P[:,0];Y=Y[n:]
 def iou(a,b):return float((a&b).sum()/(a|b).sum()) if (a|b).any() else None
 from PIL import ImageDraw
 sheet=Image.new('RGB',(576,212*len(P)));errors=[]
 with open('area_results.csv','w') as f:
  w=csv.writer(f);w.writerow(['id','reference_pct','estimated_pct','leaf_iou','spot_iou'])
  for i,(p,y) in enumerate(zip(P,Y)):
   k=R[n+i]['id'];a=fraction(y);b=fraction(p);w.writerow([k,a,b,iou(p[0],y[0]),iou(p[1],y[1])])
   if b!=None:errors.append(abs(a-b))
   ImageDraw.Draw(sheet).text((0,i*212),f'{k}     photo                       reference {a:.2f}%                   estimate '+(f'{b:.2f}%' if b!=None else 'missing'))
   for j,m in enumerate([None,y,p]):
    im=I[n+i].copy()
    if m!=None:
     im[~m[0].numpy()]//=4;im[m[1].numpy()]=[255,110,20]
    sheet.paste(Image.fromarray(im),(j*192,i*212+20))
 sheet.save('area_preview.jpg',quality=94)
 result=dict(leaf_iou=iou(P[:,0],Y[:,0]),spot_iou=iou(P[:,1],Y[:,1]),mae_pp=np.mean(errors),measured=len(errors))
 print(result);json.dump(result,open('area_metrics.json','w'),indent=2)
