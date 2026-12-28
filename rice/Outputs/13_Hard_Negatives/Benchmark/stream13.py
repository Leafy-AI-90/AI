"""Score locked checkpoints as they become available. No selection before both are scored."""
from compare13 import *
if __name__=='__main__':
 scope();aggregate(['A','verifier'])
 for tag in ['HN','control']:
  deadline=time.monotonic()+3600
  while not (storage/f'{tag}_screen.json').exists():
   time.sleep(3)
   if time.monotonic()>deadline:raise TimeoutError(tag)
  evaluate(tag)
  verify(tag,'verify')
 choose(aggregate(arms)[0])

