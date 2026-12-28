from multiscale import *
import time
torch.set_num_threads(5)
m=Multiscale().to(memory_format=torch.channels_last)
x=torch.rand((16,3,192,192)).to(memory_format=torch.channels_last)
im=Image.new('RGB',(1800,1200))
a=np.zeros((512,512),np.float32)
for k in range(2):
 m.train()
 t=time.time()
 for j in range(10):
  m.zero_grad();z=m(x);z.mean().backward()
 train=(time.time()-t)/10
 m.eval();t=time.time()
 for j in range(10):y=predict(im,a,None,m)
 print(train,(time.time()-t)/10,flush=True)
