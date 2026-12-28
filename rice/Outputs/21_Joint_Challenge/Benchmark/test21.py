"""Verify independent component precision routine against prior paired metrics."""
from score21 import *
def test():
 d=s.ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 for n in (128,512):
  ids,b=load_mask(primary,n);records=[]
  for j,r in enumerate(rr):
   gt=np.asarray(d.pair(r)[1].resize((n,n),Image.Resampling.NEAREST))>127
   if r['label']=='Blast':records+=list(component_rows(gt,b[j],b[j],n))
  old=next(q for q in read(prev/'metrics.csv') if q['model']==primary and int(q['grid'])==n)
  assert sum(q['matched'] for q in records)==int(old['matched'])
  assert sum(q['ref_tiny'] for q in records)==int(old['tiny'])
  assert len(records)-int(old['matched'])==int(old['unmatched'])
  assert sum(q['added_component'] for q in records)==0
  print(n,len(records),sum(q['pred_tiny'] for q in records),sum(q['pred_tiny']*q['matched'] for q in records))
if __name__=='__main__':test()
