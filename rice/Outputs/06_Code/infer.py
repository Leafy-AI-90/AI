"""Inference from local files, without the source dataset. Output is at the evaluation resolution."""
import argparse,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'06_Code'/'core'))
from net import *
from PIL import ImageOps
from safetensors import safe_open
@torch.inference_mode()
def infer(tag,photo):
 path=root/'04_Models'/tag/'model.safetensors'
 info=json.loads((path.parent/('runtime.json' if tag=='previous' else 'locked.json')).read_text())
 assert digest(path.read_bytes())==info.get('sha256',info.get('hash'))
 with safe_open(str(path),framework='pt',device='cpu') as f:
  t=float(f.metadata()['threshold'])
 state=load_file(str(path))
 e=SegformerModel(SegformerConfig.from_pretrained(str(base/'backbone'),local_files_only=True))
 h=Pyramid()
 for module,prefix in [(e,'encoder.'),(h,'head.')]:
  module.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
 x=prep(ImageOps.exif_transpose(Image.open(photo)))[None]
 q=probs(h.eval(),maps(e.eval(),x))[0,0].numpy()
 return q,t
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('image',type=Path)
 p.add_argument('output',type=Path)
 p.add_argument('--model',choices=['previous','encoder','head_only','all95','with_annotations'],default='encoder')
 args=p.parse_args()
 q,t=infer(args.model,args.image)
 with open(args.output,'xb') as f: Image.fromarray((q>=t).astype(np.uint8)*255).save(f,format='PNG')
 print('Visual symptom pixels',int((q>=t).sum()),'of 16384. Threshold',t)
