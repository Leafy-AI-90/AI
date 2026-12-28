"""Run the development-cache checks once the higher-priority maps have passed readback."""
from resume import alive,available,command
from recovery import log,sys,time
import subprocess

def finish():
    for proc in sys.argv[1:]:
        while alive(int(proc)):time.sleep(10)
    subprocess.run(command("verify.py"),check=True)
    failures=[]
    for key in ["Tiny","Tile","round10"]:
        while available()<2.6:time.sleep(15)
        log(supplement_started=key)
        result=subprocess.run(command("supplement.py",key))
        if result.returncode:failures.append(key)
    subprocess.run(command("verify.py","--all"),check=True)
    assert not failures,failures

if __name__=="__main__":finish()
