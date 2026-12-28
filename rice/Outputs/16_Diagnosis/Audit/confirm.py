"""Verify changed flags using the unmodified single-photo entry points for each method."""
from decode import OUT,HERE,torch,read,save,read_image
from candidate import predict as combined
from live import predict as base
torch.set_num_threads(2)
def run():
    change=read(HERE/'decoder_changes.csv')
    out=[]
    for row in change:
        for mode in ('screen','native'):
            im=read_image(OUT/'02_Sources/JournalData'/row['path'], mode)
            a=base(im,'A','filtered',128)[1]
            b=combined(im,'combined',128)[1]
            assert a['alert']==b['baselineAlert']==int(row['a_'+mode]),row['id']
            assert b['alert']==int(row['combined_'+mode]),row['id']
            out.append(dict(id=row['id'],decode=mode,label=row['label'],a_size=a['largest_at128'],a_alert=int(a['alert']),
                            combined_size=b['largestAt128'],combined_alert=int(b['alert']),veto=int(b['vetoApplied'])))
    print('Single-photo equivalence',len(out))
    save('single_photo.csv',out)
if __name__=='__main__':run()
