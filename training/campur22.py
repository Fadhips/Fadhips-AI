"""Linearly interpolate the original and the two fine-tuned checkpoints."""
from latih2 import load,save,Path,sys,torch

if __name__=='__main__':
    old,rehearsed,code,out=map(Path,sys.argv[1:])
    a,b,c=[load(d)[0] for d in (old,rehearsed,code)]
    with torch.no_grad():
        for x,y,z in zip(a.parameters(),b.parameters(),c.parameters()):
            x.mul_(.35).add_(y,alpha=.25).add_(z,alpha=.40)
    out.mkdir(exist_ok=True)
    (out/'pairs.json').write_bytes((old/'pairs.json').read_bytes())
    save(a,out)
