"""Two-turn phrasing absent from cakap22, on familiar topics and answers."""
from uji2 import evaluate,ROOT,Path,json,sys

def panel():
    data=json.loads((ROOT.parent/'model/materi.json').read_text())
    for line in (ROOT/'opus2.txt').read_text().splitlines():
        _,key,_,desc,example=line.split('|')
        data[key]=(desc,example)
    sets={'arti':[],'contoh':[]}
    for key,(desc,example) in data.items():
        for label,q,a in [('arti','artinya apa ya',desc.split('. ')[0].rstrip('.')+'.'),
                          ('contoh','beri contoh dong',example)]:
            sets[label].append(dict(q='tolong bahas '+key+'\n'+q,expected=a,output=None))
    return sets

if __name__=='__main__':
    result={}
    for path in sys.argv[2:]:
        scores=evaluate(Path(path),panel(),128)
        result[Path(path).name]={k:v[1:] for k,v in scores.items()}
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
