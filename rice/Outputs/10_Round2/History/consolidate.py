from baselines import *
def gather():
 d=ds();rr=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 refs={j:np.asarray(d.pair(r)[1]) for j,r in enumerate(rr) if r['label']=='Blast'}
 old_screen=read(ev.old/'photo_screen_details.csv')
 screenmap={r['id']:r['source_label'] for r in old_screen if r['method']=='encoder'}
 assert len(screenmap)==894
 summary=[];screen=[];frags=[]
 for tag in tags:
  path=here if tag in missing else saved
  scores=read(path/(tag+'_results.csv'))
  for grid in (128,512):
   v={r['partition']:r for r in scores if int(r['grid'])==grid}
   a=v['all_Blast'];b=v['all_Brownspot']
   summary.append(dict(model=tag,grid=grid,threshold=a['threshold'],small=a['small_match'],total_small=a['small_count'],tiny=a['tiny_hit'],total_tiny=a['tiny'],matched=a['matched'],regions=a['regions'],unmatched=a['unmatched'],pooled_iou=a['IoU'],primary=v['primary_Blast']['IoU'],challenge=v['challenge_Blast']['IoU'],external=v['external_Blast']['IoU'],brown=b['brown_overlap']))
   z=np.load(path/(tag+'_'+str(grid)+'.npz'));assert list(z['ids'])==[r['id'] for r in rr] and float(z['threshold'])==float(a['threshold'])
   cc=[];counts={}
   for j,y in refs.items():
    gt=np.asarray(Image.fromarray(y).resize((grid,grid),Image.Resampling.NEAREST))>127
    p=z['pred'][j]
    aa,n=label(gt,np.ones((3,3)));bb,m=label(p,np.ones((3,3)))
    tab=np.bincount((aa*(m+1)+bb).ravel(),minlength=(n+1)*(m+1)).reshape(n+1,m+1)
    area=tab.sum(0)[1:];i=tab[1:,1:]
    q=i/np.maximum(tab.sum(1)[1:,None]+area[None,:]-i,1)
    u,w=linear_sum_assignment(q,maximize=True)
    misses=np.ones(m,dtype=bool);misses[w[q[u,w]>=.5]]=False
    cc.extend(area[misses]);counts[rr[j]['id']]=int(misses.sum())
   assert len(cc)==int(a['unmatched'])
   frags.append(dict(tag=tag,grid=grid,total=len(cc),one=cc.count(1),four_or_fewer=sum(i<=4 for i in cc),median=float(np.median(cc)),most=max(counts,key=counts.get),peak=max(counts.values())))
  detail=read(path/(tag+'_screen.csv')) if tag in ['run01','res256','res512'] else [r for r in old_screen if r['method']==tag]
  assert len(detail)==894 and screenmap=={r['id']:r['source_label'] for r in detail}
  for cl in ['Blast','Healthy']:
   s=[r for r in detail if r['source_label']==cl]
   flag=sum(int(r['flag']) for r in s)
   screen.append(dict(method=tag,label=cl,n=len(s),flagged=flag,frac=flag/len(s)))
 for filename,records in [('comparison',summary),('fragments',frags),('screen_summary',screen)]:
  f=here/(filename+'.csv');savecsv(f,records)
  existing=read(saved/f.name);actual=read(f)
  assert list(existing[0])==list(actual[0]) and all(r in actual for r in existing),[r for r in existing if r not in actual]
 print('Tags',tags,flush=True)
def trials():
 d=ds();seeds=[];old=[]
 for run in ['run01','run02']:
  per=read(base/run/'per_image.csv')
  lock=json.loads((base/run/'locked.json').read_text())['choice']
  for method in sorted(set(r['method'] for r in per)):
   r=[f for f in per if f['method']==method and f['label']=='Blast']
   br=[f for f in per if f['method']==method and f['label']=='Brownspot']
   assert len(r)==30 and len(br)==18
   a=ev.agg('all_Blast',method,r);b=ev.agg('all_Brownspot',method,br,True)
   seeds.append(dict(run=run,method=method,selected=int(method==lock['name']),grid=128,threshold=r[0]['threshold'],iou=a['IoU'],small=a['small_match'],total_small=a['small_count'],matched=a['matched'],regions=a['regions'],unmatched=a['proposed']-a['matched'],brown=b['brown_overlap']))
 savecsv(here/'trials.csv',seeds)
 for section,part in [('rice_compare','primary'),('rice_challenge','challenge')]:
  per=d.csv('runs/'+section+'/per_photo.csv')
  for method,grid in sorted(set((r['method'],r['grid']) for r in per)):
   for cl in ['Blast','Brownspot']:
    g=[r for r in per if r['method']==method and r['grid']==grid and r['source']==cl]
    if g:old.append(legacy(g,method,grid,part,cl))
 g=[r for r in d.csv('external/validation.csv') if r['id']!='pooled']
 old.append(legacy(g,'Pyramid','128','external','Blast'))
 savecsv(here/'generic_models.csv',old)
def legacy(g,method,grid,part,cl):
 totals={k:sum(int(x[k]) for x in g) for k in ['tp','fp','fn']}
 tp=totals['tp']
 return dict(method=method,grid=grid,partition=part,label=cl,n=len(g),threshold=g[0]['threshold'],**totals,iou=tp/sum(totals.values()),marked_overlap=tp/(tp+totals['fn']),matched=sum(int(r['found']) for r in g) if 'found'in g[0] else '',regions=sum(int(r['components']) for r in g) if 'components' in g[0] else '')
if __name__=='__main__':gather();trials()
