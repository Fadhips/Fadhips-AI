"""Tiga jaringan kecil untuk demonstrasi klasifikasi offline."""
import json, torch, random, math
import numpy as np
from PIL import Image, ImageDraw
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
torch.manual_seed(2026)
rng=random.Random(2026)

def shape(c):
    im=Image.new('L',(72,72))
    pen=ImageDraw.Draw(im)
    r=rng.uniform(20,29)
    points=[]
    angle=rng.uniform(-.18,.18)
    for i in range([90,4,3][c]):
        a=angle+math.pi*2*i/[90,4,3][c]+[-1,-math.pi/4,-math.pi/2][c]
        radius=r+rng.uniform(-1.3,1.3)
        points.append((36+radius*math.cos(a),36+radius*math.sin(a)))
    pen.line(points+[points[0]],255,width=rng.randint(2,6),joint='curve')
    im=im.crop(im.getbbox()).resize((16,16),Image.Resampling.BOX)
    return np.asarray(im).flatten()/255

def tone(c):
    # Energi di 32 pita, jarak 50 Hz, frekuensi 100 hingga 1650 Hz.
    f=rng.uniform(*[(115,390),(410,890),(910,1640)][c])
    t=np.arange(800)/8000
    wave=np.sin(2*np.pi*f*t+rng.random()*6)
    spec=abs(np.fft.rfft(wave*np.hanning(len(t))))
    x=spec[8:168].reshape(32,5).max(1)
    return x/x.max()

def motion(c):
    dx,dy=[(1,0),(-1,0),(0,1),(0,-1),(0,0)][c]
    d=rng.uniform(.17,.7)
    return [v*d*i/7+rng.uniform(-.024,.024) for i in range(1,8) for v in (dx,dy)]

result={}
for method,labels in [(shape,['Lingkaran','Persegi','Segitiga']),(tone,['Rendah','Sedang','Tinggi']),(motion,['Kanan','Kiri','Bawah','Atas','Diam'])]:
    n=len(labels)
    x=torch.tensor(np.array([method(i%n) for i in range(n*850)]),dtype=torch.float32)
    y=torch.arange(len(x))%n
    net=nn.Sequential(nn.Linear(x.size(1),48),nn.ReLU(),nn.Linear(48,n))
    opt=torch.optim.Adam(net.parameters(),lr=.009)
    split=n*700
    for epoch in range(22):
        for ids in torch.randperm(split).split(96):
            loss=nn.functional.cross_entropy(net(x[ids]),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(method.__name__,split,int((net(x[split:]).argmax(1)==y[split:]).sum()),'/',len(y)-split)
    result[method.__name__]=[labels]+[p.detach().numpy().round(6).astype(float).tolist() for p in net.parameters()]
Path('media.json').write_text(json.dumps(result,separators=(',',':')))
