from PIL import Image,ImageDraw,ImageFilter
import csv,numpy as np
R=list(csv.DictReader(open('area.csv')))
out=Image.new('RGB',(960,1152))
for i,(r,line) in enumerate(zip(R,open('polygons.txt'),strict=True)):
 k=r['id'];m=Image.new('L',(192,192));ImageDraw.Draw(m).polygon([min(191,round(float(t)*3.2)) for t in line.split()],255)
 m.save('leaves/'+k+'.png');s=Image.open('spots/'+k+'.png').convert('L');im=Image.open('photos/'+k+'.jpg')
 for b,c in [(m,'cyan'),(s,'orange')]:
  im.paste(c,(0,0,192,192),Image.fromarray(np.array(b)-np.array(b.filter(ImageFilter.MinFilter(3)))))
 ImageDraw.Draw(im).text((1,1),str(i));out.paste(im,(i%5*192,i//5*192))
 print(i,round((np.array(m)>0)[np.array(s)>0].mean(),3))
out.save('boundaries.png')
