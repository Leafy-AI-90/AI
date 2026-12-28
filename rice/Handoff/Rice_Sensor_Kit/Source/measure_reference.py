"""Optional. Run python measure_reference.py path/to/Lopin_as7265x_bottom.stl
and optionally pass KennyLau_CylinderAdapter.stl as second input. Units mm."""
import sys,numpy as np
p=np.array([l.split()[1:] for l in open(sys.argv[1]) if 'vertex' in l],float)
def fit(s):
 x,y,r=np.linalg.lstsq(np.c_[2*s,np.ones(len(s))],np.sum(s*s,axis=1),rcond=None)[0]
 D=2*np.sqrt(r+x*x+y*y)
 assert np.max(abs(np.linalg.norm(s-[x,y],axis=1)-D/2))<.002
 print('x %.4f y %.4f diameter %.4f'%(x,y,D))
 return x,y
pts=[]
for x,y in [(10.55,5.2),(30.5,5.2),(10.55,40.7),(30.5,40.7)]:
 pts.append(fit(np.unique(p[(np.linalg.norm(p[:,:2]-[x,y],axis=1)<2.1)&np.isclose(p[:,2],24),:2],axis=0)))
print('pitch',np.ptp(pts,axis=0))
if len(sys.argv)>2:
 q=np.fromfile(sys.argv[2],dtype='3f4,(3,3)f4,u2',offset=84)['f1'].reshape(-1,3)
 r=np.unique(q[(q[:,2]==0)&(np.abs(q[:,0])<14),:2],axis=0)
 fit(r)
