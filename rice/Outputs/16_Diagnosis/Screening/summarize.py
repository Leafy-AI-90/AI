from pathlib import Path
import csv,numpy as np
from collections import Counter
D=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
 with (D/p).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(D/'screen.csv')
byid={r['id']:r for r in rows}
groups=dict(E='margin or background intersection',T='tip or narrow end',F='object-like structure or occlusion',U='faint or unclear',S='discrete interior spot',L='interior streak',P='pale patch')
codes='ELLUUESEESSSFEEESPPESEELEPLEEESEESPTTEEEESFESEETETESEELEEELESUTELTEELUEELEEULLEEELSTFEUELTLSEUSUFTPETEEFPEELTEPESFL'
miss=["tiny dark vertical fleck with a small response","many dark specks, several tiny separated responses","peak at left margin, darker line farther down blade","faint mark inside response near tip end","peak over margin near a small darker spot","small dark interior fleck","tiny narrow response near left margin","yellow-green streak and tiny brown mark","thin vertical reddish line","two nearby dark flecks","small dark flecks near a fork in the blade","long narrow dark streak inside blade","response near edge, faint interior marks","small marks along longitudinal veins","multiple tiny separated reddish spots","small distinct interior spot","elongated discolouration, partial response","similar composition and streak to tile 17","dark horizontal streak without a threshold crossing","margin response near narrow blade end","line and spot along discoloured edge","narrow mark at right margin"]
index=read(D/'review_index.csv')
assert len(codes)==115 and len(miss)==22
views={r['id']:r for r in read(D.parent/'Augmentation/Benchmark/photo_views.csv')}
for r in index:
 s=byid[r['id']]
 i=int(r['number'])-1
 r['visual_cue']=groups[codes[i]] if r['target']=='healthy' else miss[i]
 r['stage']=s['stage']
 for key in ['A_alert','combined_alert','raw_largest','raw_area','peak','context_peak','raw_native_largest','eligible','forest_max']:r[key]=s[key]
 for key in ['flip','rot90','mean','combined_mean']:r[key]=views[r['id']][key]
save('reviewed_cases.csv',index)
for name in ['healthy','miss']:
 z=[r for r in index if r['target']==name]
 print(name,Counter(r['visual_cue'] for r in z) if name=='healthy' else '',Counter((r['flip'],r['rot90'],r['mean']) for r in z))
 print('median native largest', np.median([float(r['raw_native_largest']) for r in z]),'at least 128 native',sum(int(r['raw_native_largest'])>=128 for r in z))
for r in index:
 if r['target']=='miss':print(r['id'],r['stage'],r['raw_largest'],r['raw_native_largest'],r['mean'])
a=[r for r in rows if r['label']=='Healthy' and r['A_alert']=='1']
for k in ['blocked_area','blocked_total','blocked_peak','eligible','raw_veto']: print(k,Counter(r[k] for r in a))
print('forest votes split',sum(float(r['forest_max'])>=.35 and float(r['forest_min'])<.35 for r in a if r['eligible']=='1'))
print('raw vs previous')
for src,grp in [('Rifat healthy',[r for r in rows if r['label']=='Healthy']),('Rifat blast',[r for r in rows if r['label']=='Blast'])]:
 print(src,sum(int(r['raw_largest'])>=8 for r in grp),sum(int(r['eligible']) for r in grp),sum(int(r['raw_veto']) for r in grp))
for name in ['healthy','miss']:
 z=[r for r in index if r['target']==name and r['stage']!='forest']
 print(name,Counter(r['visual_cue'] for r in z) if name=='healthy' else '',Counter((r['flip'],r['rot90'],r['mean']) for r in z))
for tag in ['Healthy','Blast']:
 for flag in ['0','1']:
  z=[r for r in rows if r['label']==tag and r['A_alert']==flag]
  print(tag,flag,'A context local low',sum(float(r['context_at_largest'] or 1)<.5 for r in z),'p>=.99',sum(float(r['peak'])>=.99 for r in z),'context median',np.median([float(r['context_peak']) for r in z]))
totals=[]
for field,tag in [('A_alert','A_filtered'),('combined_alert','combined')]:
 for y in ['Healthy','Blast']:
  for k in ['1','0']:
   z=[r for r in rows if r['label']==y and r[field]==k]
   totals.append(dict(model=tag,source='Rifat',label=y,flag=k,n=len(z),**{'median_'+key:np.median([float(r[key]) for r in z]) for key in ['peak','context_peak','raw_largest','raw_area','raw_native_largest']},peak_ge_99=sum(float(r['peak'])>=.99 for r in z)))
save('cohorts.csv',totals)
