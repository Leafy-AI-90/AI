"""Exercise live CLI defaults against fixed benchmark and screen outputs. Fresh outputs only."""
import csv
from live import *
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def check():
    tag,mode,why=selection()
    assert why=='selected.json'
    key=tag+'_'+mode
    folder=root/'Benchmark'/(key if mode=='de' else tag)
    results=[]
    screen={r['id']:r for r in read(folder/'screen.csv') if r['model']==key}
    assert len(screen)==894
    chosen=next((k for k,v in screen.items() if v['label']=='Healthy' and v['previous']=='1' and v['flag']=='0'),'Healthy0134')
    cases={'Rifat0166':root.parent/'02_Sources/JournalData/Rifat/Rice Blast/RB_166.jpg',chosen:root.parent/'02_Sources/JournalData/Rifat/Healthy'/('HL_'+str(int(chosen[7:]))+'.jpg')}
    for k,photo in cases.items():
        output=here/'checks'/('selected_'+k+'.png')
        info=main([str(photo),str(output),'--grid','128','--decode','screen'])
        expected=screen[k]
        assert info['largest_at128']==int(expected['largest']) and info['pixels']==int(expected['pixels']) and info['alert']==bool(int(expected['flag']))
        results.append(dict(id=k,**info))
    check_id='Blast/BLAST2_001.jpg'
    z=np.load(folder/(mode+'_512.npz'))
    j=list(z['ids']).index(check_id)
    photo=root.parent/'11_Suppression/Engine/checks/original.jpg'
    output=here/'checks'/'selected_512.png'
    info=main([str(photo),str(output),'--grid','512','--decode','native'])
    diff=int(((np.asarray(Image.open(output))>0)!=z['pred'][j]).sum())
    results.append(dict(id=check_id,**info,delta=diff))
    assert diff==0
    (here/'checks'/'selected_results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':check()
