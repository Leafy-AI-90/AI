from pathlib import Path
import sys,collections
import eval_fixed as ev
from predict import load
from net import *
from approve import read,sha
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(2)
here=Path(__file__).resolve().parent
saved=here.parents[1]/'09_Reviewed'/'Benchmark'
original=ev.model
def loader(tag):
 if tag in ('run01','previous'):
  return (*load('run01' if tag=='run01' else 'run02'),256)
 return original(tag)
ev.model=loader
ev.dest=here
tags=['run01','previous','head_only','encoder','with_annotations','all95','res256','res512']
missing=['run01','previous','head_only','with_annotations']
def generate():
 for t in missing:
  ev.score(t)
  p=(base/'run01/probabilities.npz') if t=='run01' else ev.old/(t+'.npz')
  z=np.load(here/(t+'_128.npz'));q=np.load(p)
  assert list(z['ids'])==list(q['ids']) and np.array_equal(z['pred'],q['probability']>=float(z['threshold']))
  print(t,'128 grid exactly reproduced',flush=True)
 ev.screen('run01')
if __name__=='__main__':generate()

