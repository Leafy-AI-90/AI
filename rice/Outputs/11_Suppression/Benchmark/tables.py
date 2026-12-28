from recheck import *
import shutil,re
def combine():
 old=read(B/'comparison.csv')
 overview=read(here/'new_scores.csv')
 screens=read(here/'new_screen.csv');frag=read(here/'new_fragments.csv')
 cases=read(here/'per_screen.csv')
 pairs=read(here/'paired_regions.csv');sr=read(here/'paired_screen.csv')
 allrows=[];new=[]
 for a in overview:
  if a['grid']!='128':continue
  name=a['model'];full=next(r for r in overview if r['model']==name and r['grid']=='512')
  t={r['label']:r for r in sr if r['method']==name}
  def n(label):return int(next(r for r in screens if r['method']==name and r['label']==label)['flagged'])
  r=dict(model=name,small=int(a['small']),tiny=int(a['tiny']),healthy=n('Healthy'),blast=n('Blast'),native_small=int(full['small']),native_tiny=int(full['tiny']),native_unmatched=int(full['unmatched']),singletons=int(next(r['one'] for r in frag if r['tag']==name and r['grid']=='512')),unmatched_128=int(a['unmatched']),iou=a['pooled_iou'],brown=a['brown'],native_iou=full['pooled_iou'])
  for side in ['128','512']:r['lost'+side]=sum(int(v['guard_control'])==1 and int(v[name])==0 for v in pairs if v['grid']==side)
  for lab in ['Blast','Healthy']:
   for metric in ['lost','added']:r[lab.lower()+'_'+metric]=int(t[lab][metric])
  r['passes']=int(r['healthy']<123 and r['blast_lost']==0 and r['lost128']==0 and r['lost512']==0 and r['native_unmatched']<=136 and r['singletons']==0)
  new.append(r)
 base=next(r for r in old if r['model']=='guard_control')
 assert all(float(new[0][k])==float(base[k]) for k in list(base)[1:-3])
 for r in old:
  if r['model']=='guard_control':continue
  allrows.append({k:r[k] if k in list(base)[:-3] else '' for k in new[0]})
 allrows+=new
 savecsv(here/'comparison.csv',allrows)
 for before,after in [('both_grids',overview),('fragments_all',frag),('all_screen',screens)]:savecsv(here/(before+'.csv'),read(B/(before+'.csv'))+after)
 savecsv(here/'changes.csv',[r for r in cases if int(r['change'])])
 savecsv(here/'trials.csv',read(prior/'History/trials.csv'));savecsv(here/'generic_models.csv',read(prior/'History/generic_models.csv'))
 return new,allrows
def report(choice):
 new,allrows=combine();best=next(r for r in new if r['model']==choice)
 assert best['passes']
 stress=read(here/'robustness.csv');scope=json.loads((here/'scope.json').read_text())
 cases=read(here/'changes.csv')
 def removed(tag):return sorted(r['id'] for r in cases if r['method']==tag and r['label']=='Healthy' and r['change']=='-1')
 assert len(new)==27 and len(allrows)==43
 assert [(a['case'],a['Blast_flags']) for a in stress if a['method']==choice]==[(t,'452') for t in ('original','q85','scale75')]
 assert (best['small'],best['native_small'],best['tiny'],best['native_tiny'])==(27,23,2,2)
 assert (best['blast'],best['healthy'],best['healthy_added'])==(452,115,0)
 rgb={r['id']:int(r[choice]) for r in read(here/'robustness_vetoes.csv') if r['case']=='original'}
 assert len(rgb)==575 and sorted(k for k,v in rgb.items() if v)==removed(choice)
 details=read(here/'per_image.csv')
 for n in (128,512):
  a=np.load(here/f'guard_control_{n}.npz');b=np.load(here/f'{choice}_{n}.npz')
  assert np.array_equal(a['ids'],b['ids'])
  flags=[r['label']=='Blast' for r in details if r['model']==choice and r['grid']==str(n)]
  assert sum(flags)==30 and np.array_equal(a['pred'][flags],b['pred'][flags])
  changed=(a['pred']!=b['pred']).sum((1,2))
  assert list(changed[changed>0])==[4 if n==128 else 63]
  assert a['ids'][changed>0][0]=='Brownspot/BROWNSPOT2_006.jpg'
 print('Selected comparison',best)
 for r in new:
  if r['passes']:print(r['model'],r['healthy'],r['blast'],r['native_unmatched'])
 scores=read(here/'new_scores.csv')
 x=best
 lines=['# Suppression benchmark','',f'**{choice} removed {x["healthy_lost"]} previously flagged healthy-labelled photos and added {x["healthy_added"]}.** Healthy-labelled alerts changed from 123/420 (29.29%) to {x["healthy"]}/420 ({100*x["healthy"]/420:.2f}%), a reduction of {100*(123-x["healthy"])/420:.2f} percentage points. All 452 previously flagged blast-labelled photos were retained out of 474 (95.36%). These photo-level labels do not establish disease status or correct localization.','',f'Every previously matched small reference was retained on both grids, including both tiny matches on each. The current scores are {x["small"]}/116 and {x["native_small"]}/133. Unmatched 512-grid regions changed from 136 to {x["native_unmatched"]}. Unmatched regions on the blast photos can arise from boundary mismatches, fragments or false alarms.','',f'Resolved photo IDs include {", ".join(removed(choice))}. [All changes by method](Benchmark/changes.csv) · [Original and current flags](Benchmark/per_screen.csv) · [Same target IDs](Benchmark/paired_regions.csv)','', '## Evidence and limits','',f'The comparison includes {len(new)-1} new candidate rules and 17 prior configurations including the unchanged control. The screen had been used for earlier comparisons, visual review and subsequent candidate design. The results are exploratory. Retaining every observed hit cannot guarantee no sensitivity loss on other cameras, lighting or leaves. No held-out field trial was conducted.','',f'Scoring requires at least eight connected predicted pixels on the original 128 grid to flag a photo. For the separate 48 mask pairs, assignment uses one-to-one region matching at IoU of at least 0.50 with eight-connected regions. The 30 blast-labelled photos contribute pooled IoU and region scores. The 18 brown-spot photos measure marked pixel confusion. The 116 small components occupy fewer than 32 pixels on the 128 grid. The 133 small components on the 512 grid use the same area fraction. The different connected-component counts arise from resizing. Tiny means up to four legacy pixels in area.','',f'The exact file hash sets of the 240 prior training photos, 30 development photos, 48 mask pairs and 894 screening photos do not overlap. The two checkpoint hashes were verified. Different views of the same plant cannot be ruled out. Part of the training material came from the same collection as the screen. [Scope](Benchmark/scope.json)','', '## Re-encoding check','']
 for r in stress:
  if r['method']==choice and r['case']!='original':
   lines.append(f'- {r["case"]} retained {r["Blast_flags"]}/452 original blast alerts, with {r["Healthy_flags"]} healthy-labelled alerts. {r["Healthy_retained_veto"]} healthy vetoes persisted from the original render.')
 lines+=['','Only the RGB evidence was changed. Both sets of neural evidence was held fixed. q85 means a quality-85 JPEG round trip with 4:2:0 chroma subsampling. scale75 means a bicubic resize to 75% of decoded width and height before applying the RGB check. These tests cannot measure the full network response to compression, cropping or camera changes. [Perturbation results](Benchmark/robustness.csv)','', '## Selected and earlier configurations','', 'All results below use the previously fixed eight-pixel alert rule. Small columns show counts at 128 and 512. Lower healthy alerts and fewer unmatched fragments are preferable only if sensitivity is retained.','', '| Configuration | Healthy /420 | Blast /474 | Small /116 | Small /133 | Unmatched 512 | IoU 128 |','|---|---:|---:|---:|---:|---:|---:|']
 for r in allrows:
  if r['model'] not in ('guard_control',choice) and r in new:continue
  lines.append(f"| {r['model']} | {r['healthy']} | {r['blast']} | {r['small']} | {r['native_small']} | {r['native_unmatched']} | {100*float(r['iou']):.2f}% |")
 lines+=['','The generic MobileNet reference deliberately marked both classes and covered 74.88% of brown-spot pixels. Internal seed trials and ensembles were scored only on the original available partitions. [Prior internal trials](Benchmark/trials.csv) · [Other generic logs](Benchmark/generic_models.csv) · [Complete table](Benchmark/comparison.csv) · [Both grids](Benchmark/both_grids.csv) · [Screen](Benchmark/all_screen.csv) · [Fragmentation](Benchmark/fragments_all.csv)','', '## New rules and observed regressions','', 'Pass means fewer healthy alerts, no previously flagged blast photo or small reference lost, no extra unmatched 512-grid components and no new native singletons. It is a benchmark condition only.','', '| Rule | Healthy alerts | Lost blast | Lost small 128 | Lost small 512 | Unmatched 512 | Pass |','|---|---:|---:|---:|---:|---:|---|']
 for r in new[1:]:
  lines.append(f"| {r['model']} | {r['healthy']} | {r['blast_lost']} | {r['lost128']} | {r['lost512']} | {r['native_unmatched']} | {'yes' if r['passes'] else 'no'} |")
 lines+=['','## Reproduction','', 'Run [the benchmark script](Benchmark/run.ps1) from PowerShell. It reads the previous frozen maps and the stored candidate veto caches, derives new masks and recomputes paired scores. It also verifies RGB evidence for the 575 baseline positives and runs the fixed perturbations. Source photos, weights and the previous benchmark remain unchanged.']
 lines+=['','## Method and verification','','The selected rule uses the previous guard_control probabilities. It suppresses glare-like alerts using RGB evidence and local contrast, then removes isolated components on neutral backgrounds. Model weights and the eight-pixel threshold remain unchanged. No reflected input is needed.','', 'All 30 blast-labelled prediction masks matched the control pixel for pixel at both sizes. On BROWNSPOT2_006.jpg the filter removed four predicted pixels at 128 and 63 at 512 outside marked areas. Brown-spot confusion and pooled IoU stayed unchanged.','', 'The table includes eight earlier SegFormer selections, the generic MobileNet reference and eight Round 2 configurations including the control. The candidate search includes probability checks, RGB and optical checks, glare, reflection and component removal. The separate reflected view did not improve the selected result. It cost about 101 seconds of extra neural inference on 894 photos, or 113 ms per photo, with six CPU threads and batches of eight.','', 'Healthy-labelled alerts are a proxy for false positives. A flag on a blast-labelled image may come from a different object. The strongest preservation evidence is the exact mask comparison, which covers just 30 blast-labelled photos. The quoted rates are descriptive after candidate selection.']
 (root/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 for n in re.findall(r'\]\(([^)]+)\)',(root/'README.md').read_text()):assert (root/n).exists(),n
 idx=out/'README.md';s=idx.read_text(encoding='utf-8-sig')
 if '11_Suppression/README.md' not in s:
  s=s.replace('[Latest round 2 comparison]', '[Latest suppression benchmark](11_Suppression/README.md) · [Round 2 comparison]',1)
  idx.write_text(s,encoding='utf-8-sig')
if __name__=='__main__':
 if len(sys.argv)>1:report(sys.argv[1])
 else:combine()

