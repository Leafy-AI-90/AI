"""Inspect actual zipped members in numeric order, without running archive code."""
from pathlib import Path
import zipfile,json,hashlib,io,re,csv
from collections import Counter
from PIL import Image,ImageDraw,ImageFont,ImageOps
zpath=Path('IoT-RiceMobileNet-v1.0.0.zip')
prior=Path('../../18_Healthy_Review')
def write(path,rows):
 with open(path,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def read(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(data):return hashlib.sha256(data).hexdigest()
def opened(data):return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
def generate():
 info=json.loads(Path('record.json').read_text())
 assert 'md5:'+hashlib.md5(zpath.read_bytes()).hexdigest()==info['files'][0]['checksum']
 font=ImageFont.truetype('arialbd.ttf',18)
 sub=ImageFont.truetype('arial.ttf',16)
 Path('sheets').mkdir(exist_ok=True)
 with zipfile.ZipFile(zpath) as z:
  files=[n for n in z.namelist() if not n.endswith('/')]
  pictures=[n for n in files if '/images/' in n and n.lower().endswith(('.jpg','.png','.jpeg'))]
  write('inventory.csv',[dict(member=n,bytes=z.getinfo(n).file_size,sha256=sha(z.read(n))) for n in files])
  print('archive',len(files),Counter(Path(n).parent.name for n in pictures))
  targets=sorted([n for n in pictures if '/healthy/' in n],key=lambda n:int(re.search(r'\((\d+)\)',n)[1]))
  assert len(targets)==110
  rows=[]
  for i,n in enumerate(targets):
   if i%20==0:
    sheet=Image.new('RGB',(5*296,4*414+48),'#11222a')
    d=ImageDraw.Draw(sheet)
    d.text((10,10),f'Zenodo 21140529    /    healthy folder    /    {i:03} to {min(i+19,109):03}    /    evidence only',font=font,fill='#eef9ff')
   ident=f'Z{i:03}'
   name=Path(n).name
   assert name==f'healthy({i}).jpg'
   data=z.read(n);img=opened(data)
   sheetname=f'sheets/healthy_{i//20+1:02}.jpg'
   rows.append(dict(id=ident,member=n,width=img.width,height=img.height,bytes=len(data),sha256=sha(data),rgb_sha256=sha(img.tobytes()),sheet=sheetname))
   x=i%5*296+5;y=(i%20//5)*414+48
   img.thumbnail((285,380),Image.Resampling.LANCZOS)
   sheet.paste(img,(x+(285-img.width)//2,y+(380-img.height)//2))
   d.text((x,y+382),ident,font=font,fill='#f5d89d')
   d.text((x+69,y+383),name,font=sub,fill='white')
   if i%20==19 or i==109:
    sheet.crop((0,0,1480,y+412)).save(sheetname,quality=92,subsampling=0)
  write('members.csv',rows)
if __name__=='__main__':generate()
