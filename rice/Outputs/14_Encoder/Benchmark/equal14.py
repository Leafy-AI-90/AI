from qa14 import *
from report14 import report
if __name__=='__main__':
 assert jsonfile(training_paths['FT']/'locked.json')['epoch']==2
 if '--wait' in sys.argv:
  deadline=time.monotonic()+900
  while not (training_paths['control']/'locked.json').is_file():
   if time.monotonic()>deadline:raise TimeoutError('control')
   time.sleep(5)
 if jsonfile(training_paths['control']/'locked.json')['epoch']!=2:
  generate('control2');evaluate('control2')
  for mode in names('control2'):verify('control2',mode)

