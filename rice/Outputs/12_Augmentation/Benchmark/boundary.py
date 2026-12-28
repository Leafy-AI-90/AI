"""Re-run original images singly near the operating boundary without the cached evidence."""
from common import *
from eval_fixed import model
@torch.inference_mode()
def check(arm,mode):
 name=arm+'_'+mode
 folder=here/(name if mode=='de' else arm)
 rows=[r for r in read(folder/'screen.csv') if r['model']==name]
 paths={r['id']:out/'02_Sources/JournalData'/r['path'] for r in read(out/'09_Reviewed/Benchmark/res512_screen.csv')}
 oldpair=readmodel(lock('A')[0]);context=model('res256')
 newpair=oldpair if arm=='A' else readmodel(lock(arm)[0])
 if mode=='de':
  sys.path.insert(0,str(root/'Training'));from paired import paired_mask
  dpair=readmodel(lock('D')[0])
 boundary=[r for r in rows if int(r['largest']) in (7,8) or (r['change']=='-1' and mode!='raw')]
 print('Checking',name,len(boundary),'photos individually',flush=True)
 def outputs(im,n):
  def prob(pair,side):return forward(*pair[:2],inp(im,side)[None])[0,0].numpy()
  o=prob(oldpair,512);c=prob(context,256);u=o if arm=='A' else prob(newpair,512)
  if mode=='de':return paired_mask(prob(dpair,512),u,o,c,im,n)
  return decisions(u,o,c,im,n)[mode]
 evidence=[]
 for r in boundary:
  im=read_image(paths[r['id']],'screen')
  pred=outputs(im,128);labels,_=label(pred,np.ones((3,3)))
  largest=int(np.bincount(labels.ravel())[1:].max(initial=0))
  evidence.append(dict(id=r['id'],label=r['label'],cached=int(r['largest']),single=largest,cached_pixels=int(r['pixels']),single_pixels=int(pred.sum()),alert_agreement=int((largest>=8)==bool(int(r['flag'])))))
 savecsv(here/(name+'_edge.csv'),evidence)
 assert all(v['alert_agreement'] for v in evidence)
 gt=ds();br=[r for r in gt.rows if r['role'] in ('primary','challenge','external')]
 prior=np.load(folder/f'{mode}_512.npz')
 assert [r['id'] for r in br]==list(prior['ids'])
 nset=[0,12,25,33,45]
 maskdiff=[]
 for j in nset:
  pred=outputs(gt.pair(br[j])[0],512)
  maskdiff.append(dict(id=br[j]['id'],changed=int((prior['pred'][j]!=pred).sum())))
 savecsv(here/(name+'_pixel_check.csv'),maskdiff)
 result=dict(model=name,edges=len(evidence),alert_changes=sum(1-v['alert_agreement'] for v in evidence),largest_area_changes=sum(v['single']!=v['cached'] for v in evidence),area_changes=sum(v['single_pixels']!=v['cached_pixels'] for v in evidence),mask_checks=len(nset),pixel_disagreements=sum(r['changed'] for r in maskdiff),weights=lock(arm)[1],policy=sha(here/'decision.py'))
 writejson(here/(name+'_check.json'),result)
 print(result,flush=True)
if __name__=='__main__':
 chosen=jsonfile(root/'selected.json') if len(sys.argv)<3 else dict(model=sys.argv[1],mode=sys.argv[2])
 check(chosen['model'],chosen['mode'])

