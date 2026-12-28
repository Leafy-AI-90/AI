from sheet import *
from scipy.ndimage import gaussian_filter
folder=root/'03_Annotations'/'Rifat'
folder.mkdir(exist_ok=True)
src=root/'02_Sources/JournalData'
rr=[r for r in csv.DictReader(open(src/'images.csv',encoding='utf-8-sig')) if r['id'].startswith('Rifat')]
def crop():
 panel=Image.new('RGB',(1200,6*220))
 d=ImageDraw.Draw(panel)
 info={}
 for j,id in enumerate(np.linspace(1,696,36,dtype=int)):
  r=rr[id-1]
  im=Image.open(src/r['path']).convert('RGB')
  img=im.resize((1000,1000))
  a,b,c=np.asarray(img,dtype=float).transpose(2,0,1)
  scores=gaussian_filter(np.where((a>45)&(b>15)&(a<200)&(c<130),a-b,-5),3)
  y,x=np.unravel_index(scores.argmax(),scores.shape)
  x=int(np.clip(x,100,900))-100;y=int(np.clip(y,100,900))-100
  info[str(id)]=[r['path'],x,y]
  x0=(j%6)*200;y0=(j//6)*220;panel.paste(img.crop((x,y,x+200,y+200)),(x0,y0))
  d.text((x0,y0+200),str(id))
  for k in range(0,200,20):
   d.line((x0+k,y0,x0+k,y0+4),fill='cyan');d.line((x0,y0+k,x0+4,y0+k),fill='cyan')
   d.line((x0+k,y0+195,x0+k,y0+199),fill='cyan');d.line((x0+195,y0+k,x0+199,y0+k),fill='cyan')
 (folder/'crops.json').write_text(json.dumps(info,indent=1))
 panel.save(folder/'review.png')
if __name__=='__main__':crop()
