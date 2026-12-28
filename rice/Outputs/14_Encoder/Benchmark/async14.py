"""Run follow-up scoring only after its development-selected checkpoint is locked."""
from core14 import *
from evaluate14 import evaluate
def wait_for(path,minutes=40):
 deadline=time.monotonic()+minutes*60
 while not path.is_file():
  if time.monotonic()>deadline:raise TimeoutError(path)
  time.sleep(5)
if __name__=='__main__':
 tag=sys.argv[1]
 if tag in optional:
  wait_for(training_paths[tag]/'locked.json')
  generate(tag);evaluate(tag)
 elif tag=='primary':
  wait_for(here/'control/verified.json')
  from release14 import selection
  selection()
 elif tag=='supplement':
  for p in [here/'release_check.json',here/'FTplus/verified.json',here/'controlplus/verified.json']:wait_for(p)
  from release14 import supplement
  supplement()
  from report14 import report
  report()

