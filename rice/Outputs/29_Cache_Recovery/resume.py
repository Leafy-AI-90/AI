"""Resume CPU inference. In-flight worker PIDs may be supplied to reserve their CPU budgets."""
from recovery import *
import ctypes,subprocess
from ctypes import wintypes
class Memory(ctypes.Structure):
    _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD),("total",ctypes.c_ulonglong),("available",ctypes.c_ulonglong),("padding",ctypes.c_ulonglong*5)]
def available():
    x=Memory()
    x.length=ctypes.sizeof(x)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):raise ctypes.WinError()
    return x.available/2**30
def alive(pid):
    k=ctypes.windll.kernel32
    k.OpenProcess.restype=wintypes.HANDLE
    h=k.OpenProcess(0x100000,False,pid)
    if not h:return False
    result=k.WaitForSingleObject(wintypes.HANDLE(h),0)
    k.CloseHandle(wintypes.HANDLE(h))
    return result==258
def command(name,*args):return [sys.executable,"-B","-u",str(here/name),*args]
def run():
    # Reserved, verified by their parent process. They produce the same named artifacts.
    current={int(p):int(n) for p,n in (arg.split("/") for arg in sys.argv[1:])}
    running={}
    if not current:
        for script,args in [("training.py",()),("views_check.py",()),("checks.py",("dev",)),("checks.py",("held",)),("recover_native.py",()),("controls.py",())]:
            subprocess.run(command(script,*args),check=True)
    tasks=[
        (4,["detail"]),(4,["zoom","12/E"]),(4,["12/legacy","14/FTplus"]),
        (5,["14/controlplus"]),(6,["views"])]
    if not current:tasks.extend([(3,["frozen","14/FT"]),(4,["12/B","12/C","12/D"])])
    failed=[]
    while current or running or tasks:
        for pid in list(current):
            if not alive(pid):
                log(released_pid=pid)
                del current[pid]
        for p,(n,args) in list(running.items()):
            if p.poll() is not None:
                del running[p]
                log(completed=args,returncode=p.returncode)
                if p.returncode:failed.append(args)
        busy=sum(current.values())+sum(n for n,_ in running.values())
        for job in list(tasks):
            n,args=job
            if busy+n>12 or len(current)+len(running)>=3:continue
            if "detail" in args and not all((folder(17)/f"Maps/{k}_screen.npy").exists() for k in ["A","context","B"]):
                if current:continue
                raise FileNotFoundError("Native maps did not pass verification")
            free=available()
            if free<(3.8 if "views" in args else 2.6) and busy:continue
            p=subprocess.Popen(command("legacy.py",*args))
            running[p]=job
            tasks.remove(job)
            log(starting=args,threads=n,other_threads=busy,available_gib=round(free,2))
            break
        if current or running or tasks:time.sleep(5)
    for task in ("Tiny","Tile","round10"):
        subprocess.run(command("supplement.py",task),check=True)
    subprocess.run(command("verify.py","--all"),check=True)
    assert not failed,failed
if __name__=="__main__":run()
