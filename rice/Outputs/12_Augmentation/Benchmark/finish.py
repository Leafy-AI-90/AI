from common import *
from evaluate import evaluate
from merge import publish
from external import external
import report
assert Path(report.__file__).resolve()==here/'report.py'
def wait_for(file):
 end=time.monotonic()+1000
 while not file.exists():
  time.sleep(2)
  assert time.monotonic()<end
wait_for(storage/'E_screen.json')
evaluate('E_de')
wait_for(here/'legacy/verified.json')
publish()
external()

