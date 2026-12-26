from train import *
from PIL import ImageDraw
from collections import Counter
import hashlib
torch.set_grad_enabled(False)
enc=encoder()
head=torch.load(root/'classifier.pt',weights_only=True,map_location='cpu')
seg=torch.load(root/'segmentation.pt',weights_only=True,map_location='cpu')
model=decoder(seg['dim']);model.load_state_dict(seg['state']);model.eval()
def classify_image(x):
 v=feat(enc,x)[1];s=head['state']
 return F.linear((v-head['mean'])/head['std'],s['weight'],s['bias']).softmax(1)
def outline(x):return F.interpolate(model(feat(enc,x)[0]),size=(192,192),mode='bilinear',align_corners=False).sigmoid()>=.5
def validate():
 inv=rows('inventory.csv');assert len(inv)==15701
 assert len(list((root/'photos').glob('*.jpg')))==10670
 for name in ['classification.csv','seg.csv']:
  d=rows(name);tr=[r for r in d if r['split']=='train'];va=[r for r in d if r['split']=='validation']
  for k in (['id','sha','group','block'] if name.startswith('class') else ['id']):
   assert not {r[k] for r in tr}&{r[k] for r in va}
 pred=rows('predictions.csv');allp=[]
 for i in range(0,len(pred),32):
  y=classify_image(torch.stack([tensor(r) for r in pred[i:i+32]]))
  allp.extend([head['classes'][j] for j in y.argmax(1)])
 assert allp==[r['predicted'] for r in pred]
 out=Image.new('RGB',(3*192,11*192))
 px=outline(torch.stack([tensor(r) for r in va]))[:,0].numpy()
 truth=np.stack([np.array(Image.open(root/'seg_masks'/(r['id']+'.png')))>127 for r in va])
 metrics=json.loads((root/'seg_metrics.json').read_text())
 assert [int(a.sum()) for a in [px&truth,px&~truth,~px&truth]]==[metrics[k] for k in ['tp','fp','fn']]
 for i,r in enumerate(va):
  im=Image.open(root/'photos'/(r['id']+'.jpg'))
  for j,(title,mask) in enumerate([(r['id'],None),('Published',truth[i]),('Predicted',px[i])]):
   q=im.copy()
   if j:q.paste(Image.blend(q,Image.new('RGB',q.size,('cyan' if j==1 else 'orange')),.55),mask=Image.fromarray(mask))
   ImageDraw.Draw(q).text((2,1),title,stroke_width=1,stroke_fill='black');out.paste(q,(j*192,i*192))
 out.save(root/'validation.jpg',quality=94)
 out.resize((360,1320)).save(root/'small.jpg')
 print('Verified',len(pred),'predictions and',len(va),'masks')
if __name__=='__main__':
 if len(sys.argv)==1:validate()
 else:
  im=Image.open(sys.argv[1]).convert('RGB').resize((192,192),Image.Resampling.LANCZOS)
  x=torch.from_numpy(np.array(im)).permute(2,0,1).float()/255
  x=((x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None])[None]
  print(dict(zip(head['classes'],classify_image(x)[0].tolist())))
  print('Exploratory blast mask. Do not interpret as confirmed diagnosis.')
  Image.fromarray((outline(x)[0,0].numpy()*255).astype('uint8')).save('experiment_mask.png')
