from verify import *
rows=[r for r in read(here/'verification.csv') if float(r['prior_inside_fraction'])<.85]
prior={r['id']:r for r in read(root/'04_Models/all95/additional.csv')}
g=Image.new('RGB',(3*220*2,4*246),'#141B24');gd=ImageDraw.Draw(g)
for i,r in enumerate(rows):
 uid=r['id'];mask=Image.open(here/r['mask']);prev=Image.open(root/prior[uid]['mark']);im=Image.open(here/r['image']).convert('RGB')
 l,t,x,y=Image.fromarray(np.maximum(np.asarray(mask),np.asarray(prev))).getbbox()
 cx=(l+x)//2;cy=(t+y)//2;b=max(max(x-l,y-t)*2//3,20)
 bb=(cx-b,cy-b,cx+b,cy+b)
 a=im.crop(bb).resize((218,218))
 X=i%2*660;Y=i//2*246
 g.paste(a,(X,Y));gd.text((X,Y+219),uid+' '+r['status'])
 for j,(m,c) in enumerate([(prev,[255,30,135]),(mask,[0,255,244])]):
  q=np.array(a);p=np.array(m.crop(bb).resize(a.size,Image.Resampling.NEAREST))>127
  from scipy.ndimage import binary_erosion
  q[p^binary_erosion(p)]=c;g.paste(Image.fromarray(q),(X+220*(j+1),Y));gd.text((X+220*(j+1),Y+219),['Earlier interior','New review draft'][j])
g.save(here/'edge_disagreements.png')
