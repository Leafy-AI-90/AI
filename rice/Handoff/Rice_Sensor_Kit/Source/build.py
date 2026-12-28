"""Generate mechanical prototypes. Run with Python and cadquery 2.7.0.
Units mm. Sample plane z=0. Blade travels along Y. No electronics are printed.
Run from an empty directory. This writes STL, STEP, Plates and checks.csv.
"""
from pathlib import Path
import math as m, cadquery as cq, csv, json, zipfile, struct, itertools, collections
from xml.etree import ElementTree as ET
from math import sin,cos,pi
P=Path
for f in ['STEP','STL','Plates','render_data']: P(f).mkdir(exist_ok=True)
# Parameters shared by corresponding parts
BOLT=22.5; R_BOLT=27.5; BOLT_D=3.4
CAP=8.7; FLANGE=10.0; BASE=6.1; TILE=1.5; SIDE=14.; PLAY=0.20
SLEEVE=8.; SOCKET=8.45; LED=5.2; GROOVE=.4
ADAPTER=24.5; RIM=28; LENS=8.5
PITCH=(19.96,35.72) # check only
def block(x,y,h,r=0,X=0,Y=0,Z=0):
 w=cq.Workplane('XY').box(x,y,h,centered=(True,True,False))
 if r: w=w.edges('|Z').fillet(r)
 return w.translate((X,Y,Z))
def disk(d,h,X=0,Y=0,Z=0):
 return cq.Workplane('XY').circle(d/2).extrude(h).translate((X,Y,Z))
def bore(d,X=0,Y=0): return disk(d,60,X,Y,-20)
def plate(w,l,h,p=BOLT,r=5):
 s=block(w,l,h,r)
 for x in [-p,p]: s=s.cut(bore(BOLT_D,x))
 return s
def channel(s,w=12):
 return s.cut(block(w,100,GROOVE+1,Z=-1))
def slot(s,w,l=2):
 return s.cut(block(w,l,50,Z=-10)) if w else s
def tile(e=0,h=TILE):
 b=SIDE/2+e
 return cq.Workplane('XY').polyline([(-b,-b),(b,-b),(b,b-2),(b-2,b),(-b,b)]).close().extrude(h)
def flip(s):return s.rotate((0,0,0),(1,0,0),180)
def shift(s,x=0,y=0,z=0):return s.translate((x,y,z))
def clean(s):
 b=s.val().BoundingBox()
 return shift(s,z=-b.zmin)
items={}; stats=[]; paths={}; meshes={}
def meshcheck(path,vol):
 data=path.read_bytes();n=struct.unpack_from('<I',data,80)[0]
 assert len(data)==84+50*n
 edges=collections.Counter(); verts={}; faces=[]
 for entry in struct.iter_unpack('<12fH',data[84:]):
  face=[]
  for j in (3,6,9):
   v=entry[j:j+3];face.append(verts.setdefault(v,len(verts)))
  assert len(set(face))==3,path
  faces.append(face)
  for i in range(3): edges[face[i-1],face[i]]+=1
 assert all(k==1 and edges[j,i]==1 for (i,j),k in edges.items()),path
 return list(verts),faces
def save(folder,name,s,reverse=False):
 assert s.val().isValid() and len(s.solids().vals())==1,name
 model=clean(flip(s) if reverse else s)
 path=P('STL')/folder/(name+'.stl');path.parent.mkdir(exist_ok=True)
 model.val().exportStl(str(path),tolerance=.015,angularTolerance=.09)
 meshes[name]=meshcheck(path,s.val().Volume())
 bb=model.val().copy(mesh=False).BoundingBox()
 items[name]=s;paths[name]=str(path)
 stats.append([str(path),*[round(q,3) for q in [bb.xlen,bb.ylen,bb.zlen,s.val().Volume()/1000]],len(meshes[name][1]),'PASS'])
 return name
g='00_Fit'
gauge=block(60,17,1.6,2)
for x,d in zip([-24,-15,-5,7,21],[LED,5.4,SOCKET,CAP,FLANGE]):
 gauge=gauge.cut(bore(d,x))
gauge=gauge.cut(bore(3,-30,-8.5))
save(g,'Bore_comb',gauge)
st=block(27.9,43.4,1.2,3).cut(block(15,30,4,2,Z=-1))
for x,y in itertools.product([-PITCH[0]/2,PITCH[0]/2],[-PITCH[1]/2,PITCH[1]/2]):
 st=st.cut(bore(2.9,x,y))
save(g,'Pitch_check_only',st)
save(g,'Bore_ring',disk(ADAPTER,2).cut(bore(20)))
g='12_Shared'
# Base prints with mask recess facing up. Chamfer reduces overhang inside flange recess.
base=plate(56,34,BASE).cut(bore(CAP)).cut(disk(FLANGE,2.5,Z=-1))
cone=cq.Solid.makeCone(FLANGE/2,CAP/2,.65,(0,0,1.5))
base=base.cut(cone).cut(block(3.2,4,3.3,X=0,Y=4.3,Z=-1))
base=base.cut(shift(tile(PLAY,TILE+1),z=BASE-TILE)).cut(disk(4,TILE+1,-7,0,BASE-TILE))
save(g,'Detector_stage',base)
save(g,'Lead_keeper',plate(56,17,2.4,r=4).cut(bore(7.2)))
widths=[0,1,1.5,2,3]
def code(w):return str(round(w*10)).zfill(2) if w else 'blank'
for i,w in enumerate(widths):
 s=slot(tile(),w)
 for j in range(i): s=s.cut(bore(1.2,-7,-4.5+3*j))
 save(g,'Mask_'+code(w),s)
def sleeve(d):
 return disk(12,2).union(disk(SLEEVE,6,Z=2)).cut(bore(d))
save(g,'Sleeve_52',sleeve(LED),False)
save(g,'Sleeve_54',sleeve(5.4))
# Direct head. Flat optical side faces bed. Groove faces up in slicer.
def head(h):
 s=channel(plate(56,30,h)).cut(bore(SOCKET))
 for x in [-14.7,14.7]:
  for y in [-9.2,9.2]:
   s=s.cut(block(10,6,25,2.8,X=x,Y=y,Z=-1))
 return s
for d in [3,5,8]:save('01_Fixed',f'Head_{d}',head(LENS+d-2),True)
# Rotary deck. Pivot is part of wheel. Pin carries no vertical load.
R=11
ports=[(R*sin(i*2*pi/3),R-R*cos(i*2*pi/3)) for i in range(3)]
locks=[(R*sin(i*2*pi/3+pi/3),R-R*cos(i*2*pi/3+pi/3)) for i in range(3)]
deck=plate(56,34,5.1).union(block(36,31,5.1,8,Y=11))
deck=channel(deck).cut(bore(6.2)).cut(bore(6.4,0,R)).cut(bore(3.45,*locks[0]))
save('02_Wheel','Deck',deck,True)
wheel=disk(40,6.4,0,R).union(disk(6,4,0,R,-4))
for x,y in ports:wheel=wheel.cut(bore(SOCKET,x,y))
for x,y in locks:wheel=wheel.cut(bore(3.45,x,y))
for i in range(30):
 a=2*pi*i/30
 wheel=wheel.cut(bore(3.2,20.9*sin(a),R-20.9*cos(a)))
for i,(x,y) in enumerate(ports):
 a=2*pi*i/3
 for j in range(i+1):
  u=a+.12*(j-i/2)
  wheel=wheel.cut(bore(1.25,17.95*sin(u),R-17.95*cos(u)))
save('02_Wheel','Rotor',wheel,True)
# Unconstrained board position. Only outer frame bolts use R_BOLT.
g='03_Reflectance'
save(g,'Black_back',plate(66,48,4,R_BOLT))
for name,w,l in [('Narrow',1.5,2),('Medium',3,8),('Wide',8,14),('Open',22,24),('Dark',0,0)]:
 s=slot(channel(plate(66,48,1.6,R_BOLT)),w,l)
 save(g,'Gate_'+name,s,True)
for name,h in [('Low',2.4),('Start',3.4),('High',5.4),('Shim',1.0)]:
 s=plate(66,48,h,R_BOLT).cut(block(22,24,h+2,1.6,Z=-1))
 for x in [-24,24]:
  for y in [-15.5,15.5]:
   s=s.cut(block(11,7,12,3,x,y,-1))
 save(g,'Frame_'+name,s)
# Retrofit. Lower face touches sample. Pilot fits plain end of existing cylinder.
g='04_Adapter'
for name,w,l in [('10',1,2),('15',1.5,2),('20',2,2),('Wide',8,14),('Blank',0,0)]:
 s=disk(RIM,1.6).union(disk(ADAPTER,3.4,Z=1.6).cut(bore(20)))
 s=slot(s,w,l).cut(bore(2,14,0))
 save(g,'Plug_'+name,s)
save(g,'Flat_back',block(42,31,2.4,3))
# Installed STEP components, plus simple metadata for exact exploded previews.
def at(n,z=0,x=0,y=0,inv=False):
 s=items[n];s=clean(flip(s) if inv else s)
 return shift(s,x,y,z)
configs={}
def assembly(name,poses):
 asm=cq.Assembly(name=name); parts=[]; metadata=[]
 for i,(n,xyz,colour,offset) in enumerate(poses):
  s=at(n,*xyz)
  for prev,t in parts:
   common=s.val().intersect(t.val()).Volume()
   assert common<1e-5,(name,n,prev,common)
  parts.append((n,s))
  rgb={'base':(.10,.15,.20),'top':(.21,.29,.37),'accent':(.0,.61,.60),'gold':(.95,.53,.14),'slate':(.37,.45,.51)}[colour]
  asm.add(s,name=n+'_'+str(i),color=cq.Color(*rgb))
  f=f'{name}_{i}.stl'
  s.val().exportStl('render_data/'+f,tolerance=.015,angularTolerance=.09)
  metadata.append((f,colour,offset,n))
 asm.export('STEP/'+name+'.step');configs[name]=metadata
low=[('Lead_keeper',[-8.5],'slate',-6),('Detector_stage',[-BASE],'base',0),('Mask_15',[-TILE],'gold',7)]
assembly('01_Fixed',low+[('Head_5',[0],'top',17),('Sleeve_52',[5.5,0,0,True],'accent',28)])
assembly('02_Wheel',low+[('Deck',[0],'top',16),('Rotor',[1.1],'accent',26)]+[('Sleeve_52',[5.5,x,y,True],'gold',36) for x,y in ports])
assembly('03_Reflectance',[('Black_back',[-4],'base',0),('Gate_Wide',[0],'gold',8),('Frame_Start',[1.6],'top',17)])
assembly('04_Adapter',[('Flat_back',[-2.4,-.148,-1.001],'base',0),('Plug_15',[0],'accent',10)])
# Rotational clearance, all three index positions.
for i in [0,1,2]:
 def spin(x,y):
  u=i*2*pi/3
  return (cos(u)*x-sin(u)*(y-R),R+sin(u)*x+cos(u)*(y-R))
 assert min(m.dist(spin(*p),(0,0)) for p in ports)<1e-6
 assert min(m.dist(spin(*p),locks[0]) for p in locks)<1e-6
assert m.hypot(BOLT,R)-20>3.5
assert 6.4>6 and 5.1-4>GROOVE
assert BASE-TILE>=4.5
assert abs(5.1+6.4+2-LENS-5)<1e-5
json.dump(configs,open('render_data/poses.json','w'))
with open('checks.csv','w') as f:
 c=csv.writer(f);c.writerow(['File','X mm','Y mm','Z mm','Volume cm3','Triangles','Solid and closed mesh']);c.writerows(stats)
# Universal 3MF geometry, one object per part, slicer settings left to user.
def pack(title,names):
 ns='http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
 root=ET.Element('model',{'unit':'millimeter','xml:lang':'en-US','xmlns':ns})
 resources=ET.SubElement(root,'resources');build=ET.SubElement(root,'build')
 x=y=5; ymax=0
 for k,n in enumerate(names,1):
  obj=ET.SubElement(resources,'object',id=str(k),type='model',name=n)
  mesh=ET.SubElement(obj,'mesh');v=ET.SubElement(mesh,'vertices');t=ET.SubElement(mesh,'triangles')
  vv,ff=meshes[n]; xs,ys,zs=zip(*vv); w=max(xs)-min(xs);h=max(ys)-min(ys)
  for a,b,c in vv:ET.SubElement(v,'vertex',x=f'{a:.7f}',y=f'{b:.7f}',z=f'{c:.7f}')
  for a,b,c in ff:ET.SubElement(t,'triangle',v1=str(a),v2=str(b),v3=str(c))
  if x+w>170:x=5;y=ymax+5
  assert y+h<175,(title,y,h)
  ET.SubElement(build,'item',objectid=str(k),transform=f'1 0 0 0 1 0 0 0 1 {x-min(xs)} {y-min(ys)} {-min(zs)}')
  x+=w+5;ymax=max(ymax,y+h)
 with zipfile.ZipFile('Plates/'+title+'.3mf','w',8) as z:
  z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
  z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
  z.writestr('3D/3dmodel.model',ET.tostring(root,encoding='utf-8',xml_declaration=True))
shared=['Detector_stage','Lead_keeper']+['Mask_'+code(w) for w in widths]+['Sleeve_52']*3
pack('00_Check_fit',['Bore_comb','Pitch_check_only','Bore_ring','Mask_15','Sleeve_52','Sleeve_54'])
pack('01_Fixed_start',shared+['Head_5'])
pack('01_Other_heights',['Head_3','Head_8'])
pack('02_Wheel_upgrade',['Deck','Rotor'])
pack('02_Wheel_complete',shared+['Deck','Rotor'])
pack('03_Reflectance_start',['Black_back','Frame_Start','Gate_Narrow','Gate_Medium','Gate_Wide','Gate_Open'])
pack('03_Reflectance_options',['Frame_Low','Frame_High','Frame_Shim','Gate_Dark'])
pack('04_Adapter_set',['Flat_back','Plug_10','Plug_15','Plug_20','Plug_Wide','Plug_Blank'])
print(len(items),'validated parts,',len(configs),'assemblies')
