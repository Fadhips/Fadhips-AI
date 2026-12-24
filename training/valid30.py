"""Reconstruct the fixed validation block and evaluate the shipped half precision weights."""
from medium30 import *
import gguf
tok=sp.SentencePieceProcessor(model_file=str(root.parent/'model/vocab30.model'))
test=[];train=[];seen=set()
for src,q,a in rows(Path(sys.argv[1])):
    key=q.strip().lower()
    if key in seen:continue
    seen.add(key)
    line=[1]+tok.encode('Tanya: '+q+'\nJawab: '+a)+[2]
    if len(line)>192:continue
    split=int(hashlib.sha256(key.encode()).hexdigest(),16)%20==1
    (test if split else train).append(line)
print('records',len(train),len(test),'tokens',sum(map(len,train)),sum(map(len,test)))
rng=random.Random(301)
counts={}
for i in range(100):
    if not i or j+384>len(data):
        rng.shuffle(train);data=sum(train,[]);j=0
    counts[i]=data[j:j+384].count(1)
    j+=384
print('training example starts',sum(counts.values()))
reader=gguf.GGUFReader(sys.argv[2] if len(sys.argv)>2 else root.parent/'model/fadhips-27m.gguf')
model=Model()
model.load_state_dict({t.name:torch.tensor(t.data.copy(),dtype=torch.float32) for t in reader.tensors})
sample=torch.tensor(sum(test,[])[:640]).view(-1,64)
with torch.no_grad():
    print('validation GGUF',F.cross_entropy(model(sample[:,:-1]).flatten(0,1),sample[:,1:].flatten()).item())
