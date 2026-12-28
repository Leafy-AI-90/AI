"""Systematic six-photo samples from each class. No crops or class changes."""
from sheets import *
with zipfile.ZipFile(zpath) as z:
 sheet=Image.new("RGB",(1500,860),"#10222b")
 d=ImageDraw.Draw(sheet)
 font=ImageFont.truetype('arialbd.ttf',21)
 sub=ImageFont.truetype('arial.ttf',16)
 out=[]
 for i,cls in enumerate(['healthy','leaf_blast']):
  paths=sorted([n for n in z.namelist() if '/images/'+cls+'/' in n and n.lower().endswith('.jpg')],key=lambda n:int(re.search('[0-9]+',Path(n).name)[0]))
  print(cls,len(paths))
  y=i*430
  d.text((10,y+10),f'Zenodo 21140529    /    source folder: {cls}    /    framing comparison only',font=font,fill=['#8ee3ca','#f6c18c'][i])
  for j in range(6):
   src=paths[int((j+.5)*len(paths)/6)]
   b=z.read(src)
   img=opened(b)
   out.append(dict(source_class=cls,column=j+1,member=src,sha256=sha(b)))
   img.thumbnail((240,340),Image.Resampling.LANCZOS)
   x=j*250+5
   sheet.paste(img,(x+(240-img.width)//2,y+46+(340-img.height)//2))
   d.text((x,y+391),Path(src).name,font=sub,fill='white')
 sheet.save('sheets/healthy_vs_blast.jpg',quality=94,subsampling=0)
 write('class_sample.csv',out)
 print([line for line in z.read(next(k for k in z.namelist() if k.endswith('/README.md'))).decode('utf8').splitlines() if 'CC BY' in line or 'Creative Commons' in line])
