"""Summarise the exact stored decisions and link each suppressed photo to source review sheets."""
from pathlib import Path
from collections import Counter
import csv,json,hashlib
H=Path(__file__).resolve().parent
O=H.parent
G=O/'32_Review_Trial'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with (H/p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def main():
 a=read(O/'33_Pair_Trial/Spatial/External/all_photos.csv')
 screen={r['id']:r for r in a if r['group']=='screen'}
 assert len(a)==970 and len(screen)==894
 assert all(int(r['agreement'])==max(int(r['spatial']),int(r['verified'])) for r in a)
 changed=[r for r in a if r['agreement']!=r['base']]
 assert len(changed)==26 and all(r['status']=='negative' and r['group']=='screen' for r in changed)
 keys={r['id'] for r in changed}
 assert all((t['id'] in keys)==(t['suppressed']=='1') for t in a)
 r=read(O/'24_Vetted_Training/Decisions/regions.csv')
 d=read(O/'30_Review_Import/cases.csv')
 cases={row['case_id']:row for row in d}
 save('review_exceptions.csv',[{k:r[k] for k in ('case_id','image_id','decision','flags','notes','source_label')} for r in d if r['action']=='ignore'])
 assert sum(row['action']=='ignore' for row in d)==26
 for t in r:
  if t['image_id'] in keys:
   if t['region_id'] in cases:assert cases[t['region_id']]['action']=='negative'
   else:assert t['decision']=='approve_fp'
 scores=[];veto=[]
 for name in ['nested_photos.csv','Repeat2_nested_photos.csv','Repeat3_nested_photos.csv']:
  x=read(G/name)
  assert len(x)==894 and len(set(t['id'] for t in x))==894
  assert len({(t['group'],t['fold']) for t in x})==len({t['group'] for t in x})
  assert all(screen[t['id']]['base']==t['before'] for t in x)
  dif=[row for row in x if row['before']!=row['after']]
  veto.append({row['id'] for row in dif})
  agg=Counter(row['status'] for row in dif)
  scores.append(dict(split=len(scores)+1,healthy=108-len(dif)+agg['blast'],blast=451-agg['blast'],cleared_negative=agg['negative'],lost_accepted=agg['possible'],lost_unsure=agg['unresolved'],lost_blast=agg['blast'],changes=' '.join(sorted(veto[-1]))))
 save('grouped.csv',scores)
 print(scores)
 merged=[]
 for u,t in screen.items():
  merged.append(dict(id=u,label=t['label'],review=t['status'],used_by_verifiers=t['either_fit'],joint_veto=t['base'],research_model=t['agreement'],**{'split_'+str(i+1):int(t['base']=='1' and u not in v) for i,v in enumerate(veto)}))
 save('screen.csv',merged)
 output=['# Photos cleared by the fitted model','','All 26 had only No lesion decisions for the triggered areas. This list does not certify the health of an entire photo. Each link opens the original marked region. The final column counts how often the alert was also cleared when its photo group was held out of fitting.','','| Photo | Used in verifier training | Reviewed regions | Cleared in grouped checks |','|---|---|---|---:|']
 for t in sorted(changed,key=lambda z:(z['either_fit'],z['id'])):
  u=t['id'];refs=[]
  for item in r:
   if item['image_id']!=u:continue
   assert (O/'22_FP_Review'/item['sheet']).exists()
   refs.append('[{}](../22_FP_Review/{})'.format(item['region_id'][-3:],item['sheet']))
  output.append('| {} | {} | {} | {}/3 |'.format(u,'Yes' if t['either_fit']=='1' else 'No',' · '.join(refs),sum(u in v for v in veto)))
 (H/'cleared.md').write_text('\n'.join(output)+'\n',encoding='utf-8')
 print('Total suppressed triggers',sum(t['image_id'] in keys for t in r))
 print('Repeating',sorted(set.intersection(*veto)))
 print('Disagreements with fitted removals',sorted(set.union(*veto)-keys))
 print('Used by either',Counter(r['label'] for r in screen.values() if r['either_fit']=='1'))
 print('unique photos',len({r['image_id'] for r in d if r['action']!='ignore'}))
if __name__=='__main__':main()
