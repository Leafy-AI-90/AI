from eval_fixed import *
from PIL import ImageOps
@torch.inference_mode()
def predict(tag,source,path):
 e,h,t,side=model(tag)
 img=ImageOps.exif_transpose(Image.open(source)).convert('RGB')
 s=forward(e,h,inp(img,side)[None])
 y=s[0,0].numpy()>=t
 with open(path,'xb') as f:
  Image.fromarray((y*255).astype(np.uint8)).save(f,format='PNG')
 print('Input',side,'threshold',t,'predicted pixels',int(y.sum()),'out of',int(y.size))
if __name__=='__main__':
 assert sys.argv[1] in tags
 predict(*sys.argv[1:])
