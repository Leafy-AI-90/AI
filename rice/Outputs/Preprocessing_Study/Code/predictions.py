from figures import *
R=root/'Results'
def read(p):
 with open(p,encoding='utf8') as f:return list(csv.DictReader(f))
def show():
 d=ds()
 rs=[r for r in d.rows if r['role'] in ('primary','challenge','external')]
 q=np.load(R/'truth.npz');names=list(q['ids']);y=q['y']
 assert names==[r['id'] for r in rs]
 tags=['encoder','all95','res512','A','B','C','D','E','F','G']
 predictions={}
 for tag in tags:
  a=np.load(R/(tag+'_prob.npz'));predictions[tag]=a['probability']>=a['threshold']
 rec={(r['method'],r['id']):r for r in read(R/'per_image.csv')}
 def panel(ids,tags,width,filename,title,zoom):
  header=106;h=width+45;w=width+7
  sh=Image.new('RGB',(13+w*(2+len(tags)),header+len(ids)*h+31),'#101d2a');dr=ImageDraw.Draw(sh)
  def txt(x,y,v,sz=16,c='#eeeef6'):dr.text((x,y),str(v),font=font(sz,True),fill=c)
  txt(11,9,title,23)
  txt(11,43,'Cyan is the reference. Pink is the prediction. Counts below are strict small-region matches across the whole photo.',15,'#b6cbdc')
  for j,name in enumerate(['Photo','Reference']+tags):
   txt(9+w*j,76,{'encoder':'Encoder','all95':'All95','res512':'RGB 512','A':'A  RGB 256','B':'B  RGB 512','C':'C  CLAHE','D':'D  Scharr','E':'E  Lab','F':'F  Black-hat','G':'G  Pair'}.get(name,name),16,'#7ce6dc')
  for row,uid in enumerate(ids):
   idx=names.index(uid);r=rs[idx];photo,m=d.pair(r)
   box0=(0,0,512,512)
   if zoom and uid!='PS80':
    l,t,b,c=box(*center(m,94),204);box0=tuple(round(x/4)*4 for x in (l,t,b,c))
   img=crop(photo.resize((512,512)),box0,width)
   top=header+h*row
   for j,tag in enumerate(['image','truth']+tags):
    a=np.asarray(img).copy();x=9+j*w
    if j:
     mask=y[idx] if j==1 else predictions[tag][idx]
     l,t,b,c=[k//4 for k in box0]
     p=np.asarray(Image.fromarray(mask[t:c,l:b]).resize((width,width),Image.Resampling.NEAREST))
     col0=np.array([8,249,255] if j==1 else [255,46,138])
     a[p]=a[p]*.6+col0*.4;a[nd.binary_dilation(p)^p]=col0
    sh.paste(Image.fromarray(a),(x,top))
    if j==0:title0=Path(uid).stem
    elif j==1:title0=str(rec['B',uid]['small'])+' small'
    else:
     rr=rec[tag,uid];title0=('IoU '+format(float(rr['IoU']),'.1%')) if uid=='PS80' else rr['small_matched']+' / '+rr['small']
    txt(x,top+width+5,title0,14)
  txt(9,sh.height-28,'RGB 512 is the unmodified reviewed checkpoint. B is the same checkpoint with the fitted RGB correction layer.',14,'#b6cbdc')
  sh.save(fig/filename,quality=94,subsampling=0)
 panel(['Blast/BLAST2_031.JPG','PS77','PS78','PS80'],tags,146,'predictions.jpg','Selected details and the full PS80 frame',True)
 panel([r['id'] for r in rs if r['label']=='Blast' and int(rec['B',r['id']]['small'])],tags,139,'all_small_photos.jpg','All 14 photos containing small reference regions',False)
 panel(['PS80'],['encoder','all95','res512','B','E'],224,'outlier.jpg','PS80   /   the image that changed pooled mask overlap',False)
if __name__=='__main__':show()
