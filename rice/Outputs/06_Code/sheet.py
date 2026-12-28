from data import *
from PIL import ImageDraw
root=Path('..')
def files(src):return sorted((root/'02_Sources'/'JournalData'/src/'Blast').glob('*.jpg'))
def sheet(src,ids,w,name,cols=5):
 a=Image.new('RGB',(w*cols,(w+16)*((len(ids)+cols-1)//cols)))
 draw=ImageDraw.Draw(a)
 for j,i in enumerate(ids):
  p=files(src)[i-1];im=Image.open(p).convert('RGB').resize((w,w));x=w*(j%cols); y=(w+16)*(j//cols);a.paste(im,(x,y));draw.text((x,y+w),str(i)+' '+p.name)
 a.save(root/'07_Previews'/name,quality=95)
if __name__=='__main__':
 for src in ['RiceLeafBD','Sethy']:
  n=len(files(src));print(n)
  sheet(src,np.linspace(1,n,40,dtype=int),160,src+'_screen.jpg',8)

