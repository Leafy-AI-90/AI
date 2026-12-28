"""Independent consistency checks for the alert and lesion logic."""
from anchors import *
from margin import evidence,reject
from eval_fixed import metrics
from collections import Counter
def alerts():
 rows=read(here/'inputs.csv');source={q['id']:q for q in rows if q['group']=='screen'}
 ids,a,c,b=openmaps('screen')
 rr,load=data('screen');flags=[]
 for j,q in enumerate(rr):
  uid=q['id'];active=int(source[uid]['combined']);base=int(source[uid]['A_filtered'])
  v=evidence(load(q),a[j],c[j]) if active else None
  reject_flag=reject(v)
  flags.append(dict(id=uid,label=q['source_label'],A=base,C=active,joint=int(active and not reject_flag),passed_to_new=int(active and v is not None),new_reject=int(reject_flag),forest=v['forest'] if v else '',margin=v['margin'] if v else ''))
 savecsv(here/'alert_check.csv',flags)
 print(Counter((q['label'],q['joint']) for q in flags))
 print([(q['id'],q['label']) for q in flags if q['new_reject']])
def lesions():
 d=ds();items=[q for q in d.rows if q['role'] in ('primary','challenge','external')]
 refs=read(here/'identities.csv');verification=[];changes=[];newrows=[]
 for grid in (128,512):
  targets=[r for r in refs if int(r['grid'])==grid]
  truth=[np.asarray(d.pair(q)[1].resize((grid,grid),Image.Resampling.NEAREST))>127 for q in items]
  masks={k:np.load(here/f'Masks/{k}_{grid}.npz')['pred'] for k in names}
  for k in names:
   compared=0;all_hits=0
   for j,q in enumerate(items):
    if q['label']!='Blast':continue
    mask=masks[k][j];vals,hits=metrics(truth[j],mask,grid)
    scores={int(v['region']):int(v[k]) for v in targets if v['id']==q['id']}
    assert len(scores)==vals['regions'] and sum(scores.values())==vals['matched']
    for h in hits:assert int(h['matched'])==scores[h['region']]
    compared+=len(hits);all_hits+=sum(scores.values())
   verification.append(dict(grid=grid,model=k,small_checked=compared,total_hits=all_hits))
  for before,after in [('A_filtered','combined'),('combined','separate'),('separate','learned'),('separate','detail'),('detail','fusion'),('fusion','joint'),('A_filtered','margin'),('A_filtered','M_filtered'),('combined','joint')]:
   x=masks[before];y=masks[after];pixels=int(np.sum(x!=y));photos=int(np.any(x!=y,axis=(1,2)).sum())
   newrows.append(dict(grid=grid,before=before,after=after,changed_photos=photos,changed_pixels=pixels,net_pixels=int(y.sum())-int(x.sum()),extra_outside=int(np.sum(y&~x&~np.stack(truth))),added_inside=int(np.sum(y&~x&np.stack(truth)))))
   for band in ('all','small','tiny','larger'):
    group=[r for r in targets if band=='all' or band=='larger' and not int(r['small']) or r.get(band)=='1']
    gain=[r for r in group if r[before]<r[after]]
    lost=[r for r in group if r[before]>r[after]]
    changes.append(dict(grid=grid,before=before,after=after,band=band,n=len(group),previous=sum(int(r[before])for r in group),present=sum(int(r[after])for r in group),gained=len(gain),lost=len(lost),gained_ids=' | '.join(r['id']+' #'+r['region'] for r in gain),lost_ids=' | '.join(r['id']+' #'+r['region'] for r in lost)))
 savecsv(here/'paired_checks.csv',verification);savecsv(here/'stage_changes.csv',changes);savecsv(here/'mask_changes.csv',newrows)
def confirm():
 checks={q['id']:q['joint'] for q in read(here/'alert_check.csv')}
 observed={q['id']:q['flag'] for q in read(here/'photos.csv') if q['model']=='joint'}
 assert len(checks)==894 and observed==checks
 assert sha(root/'selected.json')==jsonfile(here/'decision.json')['sha']
 print('Full independent alert replay matched all 894.')
if __name__=='__main__':
 if 'confirm' in sys.argv:confirm()
 else:lesions();alerts()
