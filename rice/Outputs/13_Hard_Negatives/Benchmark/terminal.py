"""Recompute both terminal-epoch diagnostic branches without changing the selected checkpoint."""
from cached import run
from evaluate13 import evaluate
from release13 import final_diagnostics
if __name__=='__main__':
 run()
 for t in ('HN8','control8'):evaluate(t)
 final_diagnostics()
