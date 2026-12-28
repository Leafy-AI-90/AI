"""Single-image multiscale prediction. Native full image decode in all modes."""
from pathlib import Path
import sys,argparse,json
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'Benchmark'),str(here.parent/'Fusion'),str(here.parents[1]/'15_Boundaries/Independent')]
from native import read_rgb
import candidate as old
import multiscale as ms
from PIL import Image

def selection(mode):
 if mode!='auto':return mode,'explicit'
 path=here.parent/'selected.json'
 if not path.exists():return 'A_filtered','selection absent'
 d=json.loads(path.read_text(encoding='utf-8-sig'))
 return {('A','filtered'):'A_filtered',('M','joint'):'joint'}[d['model'],d['mode']],'selected.json'

def predict(im,mode,grid):
 if mode=='A_filtered':
  from live import predict as base_predict
  mask,out=base_predict(im,'A','filtered',grid)
  return mask,out['alert']
 a,c,b=old.evidence(im)
 if mode=='combined':
  mask,out=old.output(im,(a,c,b),mode,grid)
  return mask,out['alert']
 new=ms.predict(im,a,c,ms.load())
 if mode in ['M_raw','M_filtered']:
  def mask(n):
   return old.policy.project(new,n)>=.90 if mode=='M_raw' else old.filtered(new,c,im,n)[0]
  return mask(grid),bool(old.alert(mask(128)))
 from fusion import variants,screen_flags
 return variants(im,a,c,b,new,side=grid,zoom=None)[mode],bool(screen_flags(im,a,c,b,new)[mode])

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('image',type=Path);p.add_argument('output',type=Path)
 p.add_argument('--mode',choices=('auto','A_filtered','combined','M_raw','M_filtered','separate','detail','learned','fusion','margin','joint'),default='auto')
 p.add_argument('--grid',choices=(128,512),type=int,default=512)
 a=p.parse_args()
 if a.output.suffix.lower()!='.png' or a.output.exists():p.error('Specify an unused .png file')
 mode,source=selection(a.mode)
 im=read_rgb(a.image)
 pred,alert=predict(im,mode,a.grid)
 with a.output.open('xb') as f:Image.fromarray(pred.astype('uint8')*255).save(f,format='PNG')
 print(json.dumps(dict(mode=mode,source=source,alert=alert,pixels=int(pred.sum()),grid=a.grid,decode='native')))

