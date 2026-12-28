from pathlib import Path
import csv,hashlib,shutil,collections
from PIL import Image
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root.parent;review=out/'08_Small_Lesions'/'Review'
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate():
 file=Path.home()/'Downloads'/'Leafy_review_decisions.csv'
 p=root/'Decisions'/'user_decisions.csv'
 if not p.exists():shutil.copyfile(file,p)
 assert sha(file)==sha(p)
 a=read(p);s=read(review/'annotations.csv');idx={r['id']:r for r in s}
 assert len(a)==len(s)==len(idx)==len({r['id'] for r in a})==95
 assert collections.Counter(r['decision'] for r in a)=={'accept':73,'hold':2,'revise':20}
 result=[];overrides={'Hasan0078':'Accept for training','Hasan0176':'Accept this.','Hasan0253':'Accept this'}
 for v in a:
  uid=v['id'];r=idx[uid];img=(review/r['photo']).resolve();m=(review/r['mask']).resolve()
  assert sha(m)==r['mask_sha256']==v['mask_sha256'] and sha(img)==r['image_sha256']
  assert Image.open(img).size==Image.open(m).size and set(np.unique(Image.open(m)))=={0,255}
  if uid in overrides:assert v['reviewer_note'].strip()==overrides[uid]
  accepted=v['decision']=='accept' or uid in overrides
  stage='confirm' if uid in overrides else 'additions' if accepted and v['reviewer_note'] else 'approved' if accepted else 'revise'
  result.append(dict(id=uid,source=r['source'],photo=img.relative_to(out).as_posix(),mask=m.relative_to(out).as_posix(),image_sha256=r['image_sha256'],mask_sha256=v['mask_sha256'],decision=v['decision'],reviewer_note=v['reviewer_note'],action=stage,approved_v1=int(accepted)))
 used=[r for r in result if r['approved_v1']]
 assert len(used)==76
 save(root/'Decisions'/'audit.csv',result);save(root/'Decisions'/'round2.csv',[r for r in result if r['action']!='approved'])
 save(root/'approved.csv',used)
 print(collections.Counter(r['source'] for r in used),collections.Counter(r['action'] for r in result))
if __name__=='__main__':validate()
