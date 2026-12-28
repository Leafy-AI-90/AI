from zipfile import ZipFile
from io import BytesIO,StringIO
from pathlib import Path
import numpy as np, csv,hashlib
from PIL import Image,ImageDraw
def sha(b):return hashlib.sha256(b).hexdigest()
def writecsv(p,rows):
 with open(p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 for folder in ('images','masks','valid','review','sources'): Path(folder).mkdir(exist_ok=True)
 z=ZipFile(Path.home()/'Downloads'/'Files.zip')
 allrows=[]
 for a in ['PhoneSmall1A','PhoneSmall1B','HasanSmall1']:
  q=ZipFile(BytesIO(z.read(a+'.zip')))
  for suf in ('.csv','.txt'): Path('sources',a+suf).write_bytes(q.read(a+suf))
  doi='10.17632/'+('z4hx2v3ywc.2' if 'Phone' in a else 'hx6f852hw4.2')
  for r in csv.DictReader(StringIO(q.read(a+'.csv').decode('utf-8-sig'))):
   b=q.read(r['file'])
   assert sha(b)==r['compact_sha256']
   img=Image.open(BytesIO(b))
   assert img.size==(int(r['width']),int(r['height']))
   image='images/'+r['id']+'.jpg'
   Path(image).write_bytes(b)
   allrows.append(dict(**r,archive=a,doi=doi,license='CC BY 4.0',label='blast (source image only)',image=image))
 assert len(set(r['compact_sha256'] for r in allrows))==len(allrows)==513
 writecsv('inventory.csv',allrows)
 for i in range(0,len(allrows),90):
  batch=allrows[i:i+90]
  sheet=Image.new('RGB',(1040,((len(batch)+9)//10)*123),(21,23,27));draw=ImageDraw.Draw(sheet)
  for j,r in enumerate(batch):
   im=Image.open(r['image']).convert('RGB')
   im.thumbnail((102,106))
   x=(j%10)*104;y=(j//10)*123
   sheet.paste(im,(x+(104-im.width)//2,y))
   draw.text((x+10,y+106),r['id'],fill='white')
  sheet.save('review/contact'+str(i//90)+'.jpg',quality=94)
 print(len(allrows))
