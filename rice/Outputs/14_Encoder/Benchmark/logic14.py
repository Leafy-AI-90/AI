"""Synthetic operating-rule boundary tests. No training, reference masks or evaluation images."""
from evaluate14 import *
from verification import extra_components
def run():
 green=Image.new('RGB',(512,512),(130,160,154))
 warm=Image.new('RGB',(512,512),(160,110,90))
 records=[]
 def test(name,result):
  assert result,name
  records.append(dict(test=name,passed=1))
 for n in [128,512]:
  scale=n//128
  base=np.zeros((n,n),bool)
  base[15*scale:20*scale,15*scale:20*scale]=True
  for pixels,valid in [(1,n==128),(7,n==128),(8,True),(32*scale**2-1,True),(32*scale**2,False)]:
   bits=np.zeros_like(base);loc=50*scale
   shape=8*scale
   y=np.arange(pixels)//shape;x=np.arange(pixels)%shape
   bits[loc+y,loc+x]=True
   for support in [.69,.70]:
    p=bits.astype('float32')*support
    eligible=extra_components(base,bits,p,n)
    test(f'area={pixels} grid={n} A={support}',int(eligible.sum())==(pixels if valid and support==.70 else 0))
  for dist in [scale,scale+1]:
   bits=np.zeros_like(base);loc=20*scale-1+dist
   bits[16*scale:18*scale,loc:loc+2*scale]=True
   eligible=extra_components(base,bits,bits.astype('float32'),n)
   test(f'gutter={dist} grid={n}',eligible.any()==(dist>scale))
 p=np.zeros((128,128),np.float32);p[31:34,15:18]=.999
 for im,image_name in [(green,'green'),(warm,'warm')]:
  assert alert(filtered(p,np.full_like(p,.85),im,128)[0])
  for context in [.84,.85]:
   for local in [.899,.90]:
    for remote in [7,8]:
     c=np.full_like(p,context);q=np.zeros_like(p);q[29,14]=local;q[50,60:60+remote]=.999
     result=outputs('FT',q,p,c,im,128)
     expected=local<.90 and remote<8 and (context<.85 or image_name=='green')
     test(f'{image_name} context={context} local={local} remote={remote}',not result['dual'].any() if expected else alert(result['dual']))
 savecsv(here/'logic_checks.csv',records)
 print('Synthetic checks',len(records),flush=True)
if __name__=='__main__':run()

