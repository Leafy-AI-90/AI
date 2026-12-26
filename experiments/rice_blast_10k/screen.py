from paddy import *
def read(f):return list(csv.DictReader(open(f)))
R=read('paddy.csv');O=read('split.csv')
h=np.array([int(r['phash'],16) for r in R],np.uint64);b=np.array([int(str(imagehash.phash(Image.open('photos/'+r['id']+'.jpg'))),16) for r in O],np.uint64)
bad=set();dup=set()
for i,v in enumerate(h):
 if np.bitwise_count(b^v).min()<=10:bad.add(i)
 for j in np.where(np.bitwise_count(h[:i]^v)<=9)[0]:
  if R[j]['category']!=R[i]['category']:bad.update([i,j])
  else:dup.add(i)
L=[]
for i,r in enumerate(R):
 r['screen']='conflict' if i in bad else 'similar' if i in dup else 'candidate'
 if r['screen']=='candidate':L.append(r)
save('paddy_filter.csv',R)
print(len(L),collections.Counter(r['category'] for r in L),flush=True)
Path('pdreview').mkdir(exist_ok=True)
for i in range(0,len(L),400):
 o=Image.new('RGB',(1140,1300))
 for j,r in enumerate(L[i:i+400]):
  im=Image.open('photos/'+r['id']+'.jpg').resize((57,65))
  ImageDraw.Draw(im).text((0,0),str(j),stroke_width=1,stroke_fill='black')
  o.paste(im,(j%20*57,j//20*65))
 o.save('pdreview/%02d.jpg'%(i//400),quality=90)
save('pdpool.csv',L)
