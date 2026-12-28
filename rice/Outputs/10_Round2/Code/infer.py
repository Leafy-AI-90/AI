from predict_maps import *
from policy import masks,variants
from PIL import ImageOps
@torch.inference_mode()
def predict(tag,img,grid):
 if tag=='best':tag=json.loads((ROOT/'selected.json').read_text())['method']
 substitute=tag=='guard_control'
 if substitute:tag='guard'
 assert tag in variants and grid in (128,512)
 need={'update':['update'],'clean':['update'],'context':['update','res256'],'old_filter':['res512','res256']}.get(tag,['update','res512','res256'])
 if substitute:need=['res512','res256']
 out={}
 for m in need:
  e,h,_,side=get(m)
  x=inp(img,side)[None]
  out[m]=forward(e,h,x)[0,0].numpy()
 if substitute:out['update']=out['res512']
 zero=np.zeros((512,512),np.float32)
 pr=masks(out.get('update',zero),out.get('res512',zero),out.get('res256',zero),grid,[tag])[tag]
 return pr
if __name__=='__main__':
 tag,photo,dest,grid=sys.argv[1:]
 im=ImageOps.exif_transpose(Image.open(photo)).convert('RGB')
 pred=predict(tag,im,int(grid))
 with open(dest,'xb') as f:Image.fromarray(np.uint8(pred)*255).save(f,format='PNG')
 print('Visual mark pixels',int(pred.sum()),'of',pred.size)
