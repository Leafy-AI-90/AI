from inspect_rifat import *
for i in [4]:
 uid,im,raw,x,y=info(rows[i])
 a=im.crop((x-140,y-200,x+140,y+700));d=ImageDraw.Draw(a)
 for j in range(0,900,20):
  d.text((0,j),str(j),fill='white')
  d.line((10,j,20,j),fill='cyan')
  for v in range(40,280,20):d.point((v,j),fill='cyan')
 a.save('details.png')

