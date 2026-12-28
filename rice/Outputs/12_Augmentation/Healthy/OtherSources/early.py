from check import *
p=Path('ORYSA_healthy.zip');d=Path('orysa_dir.bin')
z=ZipFile(d);z.fp=p.open('rb')
files=[i for i in z.infolist() if i.filename.lower().endswith('.jpg')]
rows=[];size=p.stat().st_size
for k,m in enumerate(files):
 m.header_offset+=361955205;m._end_offset+=361955205
 if m._end_offset>size:break
 b=z.read(m);im=Image.open(io.BytesIO(b));x=im.getexif();ex=x.get_ifd(0x8769)
 print(m.filename,im.size,x.get(274),x.get(272),x.get(306),ex.get(36867))
 if k==0:s=Image.new('RGB',(4*256,3*256),'white')
 im.draft('RGB',(256,256))
 if k<12:s.paste(ImageOps.contain(ImageOps.exif_transpose(im),(256,256)),((k%4)*256,(k//4)*256))
s.save('first.jpg',quality=94)
