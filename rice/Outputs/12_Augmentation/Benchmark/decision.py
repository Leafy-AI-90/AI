"""Locked operating rules. Inference receives pixel evidence only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'11_Suppression'/'Engine'))
from infer import filtered,policy,np
import chroma
modes=['raw','filtered','rgb','context','both','either']
def alert(mask):
 return policy.regions(mask)[1][1:].max(initial=0)>=8
def decisions(new,old,context,im,side):
 assert side in (128,512)
 raw=policy.project(new,side)>=.90
 base=filtered(old,context,im,side)[0]
 result={'raw':raw,'filtered':base if old is new else filtered(new,context,im,side)[0]}
 absent=not alert(policy.project(new,128)>=.90)
 rgb=False
 if absent and base.any():
  v=chroma.vetoes(old,context,im)
  rgb=v['rim_or_green'] or v['rim_streak']
 weak=policy.project(context,128).max()<.85
 for mode,veto in [('rgb',rgb),('context',weak),('both',rgb and weak),('either',rgb or weak)]:
  result[mode]=np.zeros_like(base) if absent and veto else base
 return result

