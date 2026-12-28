from evaluate15 import *
def launch(task):
 group='screen' if task=='screening' else 'benchmark'
 end=time.monotonic()+1800
 while not mapfile('B',group).with_suffix('.json').is_file():
  if time.monotonic()>end:raise TimeoutError(group)
  time.sleep(3)
 (here/'Masks').mkdir(exist_ok=True)
 begin=time.monotonic()
 hashes={q.name:sha(q) for q in [root/'Refinement/refine.py',root/'Refinement/pigment.py',here/'protocol.md',out/'14_Encoder/Training/verification.py']}
 if task=='screening':screening()
 else:masks();metrics()
 writejson(here/(group+'_check.json'),dict(sha256=hashes,seconds=time.monotonic()-begin))
if __name__=='__main__':
 selfcheck()
 for arg in sys.argv[1:]:launch(arg)

