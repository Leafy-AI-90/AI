import torch,torchvision as tv,csv,numpy as np,sys,time
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader(open(root/f)))
torch.set_num_threads(5)
def network(arch):
 if arch=='resnet18':
  m=tv.models.resnet18(weights='IMAGENET1K_V1');net=torch.nn.Sequential(*list(m.children())[:-2]);sel=[4,5,6,7]
 elif arch=='efficientnet_b0':net=tv.models.efficientnet_b0(weights='IMAGENET1K_V1').features;sel=[2,3,5,7,8]
 else:net=tv.models.mobilenet_v3_small(weights='IMAGENET1K_V1').features;sel=[2,4,6,8,10,12]
 return net.eval(),sel
def batch(images):
 x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
 return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
@torch.no_grad()
def features(model,images):
 net,sel=model;x=batch(images);out=[]
 for i,l in enumerate(net):
  x=l(x)
  if i in sel:
   v=x.flatten(2);out.extend([v.mean(2),v.std(2),v.amax(2),v.topk(max(1,v.size(2)//50),dim=2).values.mean(2)])
 return torch.cat(out,1).numpy()
if __name__=='__main__':
 R=read('reserve.csv')
 for arch in sys.argv[1:]:
  model=network(arch);out=[];start=time.time()
  for j in range(0,len(R),24):
   ims=[np.array(Image.open(root/'photos'/(r['id']+'.jpg'))) for r in R[j:j+24]]
   out.append(features(model,ims))
   if j%240==0:print(arch,j,round(time.time()-start),flush=True)
  np.save(root/('resfeatures.npy'),np.concatenate(out))
