from repository import *
def names(split):return set((basedir/(split+'.txt')).read_text().splitlines())
t=names('train')
assert not t&(names('val')|names('test'))
paths=sorted(n for n in entries if n.startswith(prefix+'images/') and Path(n).stem in t and re.fullmatch(r'(?:20231006_[0-9]+|Healthy_rice_leaf [(][0-9]+[)])[.]jpg',Path(n).name))
print('candidate photos',len(paths),sum(entries[q]['size']for q in paths),flush=True)
def download(path):
 return fetch(path) is not None
with concurrent.futures.ThreadPoolExecutor(5) as w:
 print('successes',sum(w.map(download,paths)),flush=True)
