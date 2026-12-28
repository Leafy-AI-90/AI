from fixed import fit
from context_gate import H,experiment,time
from combine import P, fusion
def wait_for(p):
 for step in range(720):
  if p.is_file():return
  time.sleep(3)
 raise TimeoutError(str(p))
wait_for(H/'alerts.npz')
fit()
experiment()
wait_for(P/'scored.json')
fusion()
