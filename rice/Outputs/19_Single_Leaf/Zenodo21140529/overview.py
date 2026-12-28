from sheets import *
rows=read('manifest.csv')
assert len(rows)==110
image=Image.new('RGB',(1440,2294),'#11222a')
d=ImageDraw.Draw(image)
d.text((8,8),'Zenodo 21140529    /    healthy folder    /    110 original frames    /    evidence only',font=ImageFont.truetype('arialbd.ttf',20),fill='white')
font=ImageFont.truetype('arialbd.ttf',14)
with zipfile.ZipFile(zpath) as z:
 for i,r in enumerate(rows):
  b=z.read(r['member'])
  assert sha(b)==r['sha256']
  thumb=opened(b)
  thumb.thumbnail((138,184),Image.Resampling.LANCZOS)
  x,y=(i%10)*144+3,(i//10)*205+39
  image.paste(thumb,(x,y))
  d.text((x+69,y+185),r['id'],font=font,fill='#f5d89d',anchor='mt')
image.save('all_healthy.jpg',quality=94,subsampling=0)
print(Image.open('all_healthy.jpg').size)
Image.open('all_healthy.jpg').verify()
