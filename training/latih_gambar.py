"""Decoder bersyarat untuk sprite pixel art. Semua target sintetis dibuat di sini."""
from pathlib import Path
import random, base64, json
import torch
from torch import nn
from PIL import Image, ImageDraw
import numpy as np

torch.set_num_threads(2)
torch.manual_seed(128)
rng=random.Random(32)
names=['kucing','kelinci','rumah','roket','jamur','perahu','mercusuar','kastel']
def sprite(k,a,b):
    im=Image.new('L',(32,32))
    pen=ImageDraw.Draw(im)
    def box(x,y,r,s,c):pen.rectangle((x,y,r,s),fill=c)
    def ball(x,y,r,s,c):pen.ellipse((x,y,r,s),fill=c)
    def tri(x,y,r,s,u,v,c):pen.polygon([(x,y),(r,s),(u,v)],fill=c)
    if k<2:
        if k==0:
            pen.line([(19,26),(26,26),(28,23),(28,19+b)],3,width=3)
            ball(27,18+b,29,21+b,4)
        else:ball(21,21,27,27,4)
        ball(8,14,23,29,2);ball(8,14,21,28,3);ball(11,19,19,28,4)
        for i in (8,17):ball(i,26,i+5,29,4)
        for x in (7,18):
            if k==0:
                tri(x-1,13,x+a,3+b,x+9,12,3);tri(x+1,11,x+a+1,6+b,x+6,11,5)
            else:
                ball(x+a,1,x+a+5,15,3);ball(x+a+2,4,x+a+3,12,5)
        ball(5-a,8,25+a,21,2);ball(5-a,8,24+a,20,3)
        ball(10,15,20,20,4)
        for x in (10-b,19+b):
            box(x,13,x+1,15,1);box(x,13,x,13,4)
        box(14,16,16,16,1);box(15,17,15,18,1)
        box(7,16,9,16,5);box(21,16,23,16,5)
        if k==0:
            for x in (12,15,18):box(x,9,x,10+(x==15),2)
    elif k==2:
        box(5,14,26,29,2);box(6,15,20,28,4);box(21,15,25,28,3)
        box(21+a,5,24+a,14,1);box(20+a,5,25+a,6,2)
        tri(1,17,15,3+b,30,17,1);tri(2,15,15,2+b,29,15,5)
        tri(15,2+b,20,15,29,15,2);box(12,20,17,29,1);box(16,24,16,24,4)
        for x in [7,20]:
            box(x,19,x+4,24,1);box(x+1,20,x+3,23,6);box(x+2,20,x+2,23,2)
        box(14,10,16,12,6);box(4,29,27,30,1)
    elif k==3:
        tri(4-a,26,12,13,12,23,5);tri(27+a,26,20,13,20,23,5)
        box(11,22,20,25,1);tri(12,26,19,26,16,31,6)
        ball(9-a,2,22+a,25,3);ball(9-a,2,19+a,24,4);tri(9,9,15,0,22,9,5)
        ball(11,10+b,20,19+b,1);ball(12,11+b,19,18+b,2);box(14,12+b,16,13+b,4)
        box(10,22,21,23,5)
    elif k==4:
        ball(10-a,12,21+a,29,3);ball(10-a,13,18+a,28,4)
        ball(2,3+b,29,20,5);box(2,17,29,20,0);ball(2,14,29,18,2)
        for x,y in [(6,9),(14,5),(21,9)]:ball(x,y+b,x+4,y+3+b,4)
        for x in (13,18):box(x,21,x,23,1)
    elif k==5:
        box(14+a,2,15+a,25,1);tri(14+a,2,22,4,14+a,6,5)
        tri(13+a,6,3,21+b,13+a,21+b,4);tri(17+a,8,27,21+b,17+a,21+b,3)
        pen.polygon([(1,23),(30,23),(25,29),(7,29)],fill=1)
        box(3,23,28,24,5);box(9,26,22,26,2)
    elif k==6:
        tri(8-a,29,14,6,20,29,4);tri(12,29,18,6,23+a,29,3);box(13,9,18,29,4)
        box(11,15+b,20,18+b,5);box(10,22,21,25,5)
        box(12,6,19,12,1);box(13,7,18,10,6);box(10,11,21,12,1)
        tri(9,6,15,1,22,6,5);box(14,26,17,29,1);box(6,29,25,30,1)
    else:
        box(4,17,27,29,3);box(11,8,20,29,4);tri(9,10,15,1,22,10,5)
        for x in (3,22):
            box(x,13+b,x+6,29,2);box(x,14+b,x+4,29,3)
            tri(x-2,15+b,x+3,6+b,x+8,15+b,5);box(x+2,17,x+3,20,6)
        box(14,12,16,16,2);ball(12-a,21,19+a,27,1);box(12-a,24,19+a,29,1)
    return np.asarray(im).copy()

def dataset(n):
    inputs=[];targets=[]
    for i in range(n):
        k=i%len(names)
        a,b=[rng.uniform(-1,1) for _ in range(2)]
        inputs.append([float(j==k) for j in range(len(names))]+[a,b])
        targets.append(sprite(k,round(a),round(b)))
    return torch.tensor(inputs),torch.tensor(np.array(targets),dtype=torch.long).flatten(1)
x,y=dataset(3200)
vx,vy=dataset(400)
net=nn.Sequential(nn.Linear(10,64),nn.ReLU(),nn.Linear(64,80),nn.ReLU(),nn.Linear(80,32*32*7))
opt=torch.optim.AdamW(net.parameters(),lr=.005)
for epoch in range(20):
    for ids in torch.randperm(len(x)).split(64):
        pred=net(x[ids]).reshape(-1,7)
        loss=nn.functional.cross_entropy(pred,y[ids].flatten())
        opt.zero_grad();loss.backward();opt.step()
    if (epoch+1)%5==0:
        with torch.no_grad():
            z=net(vx).reshape(len(vx),1024,7).argmax(-1)
            print(epoch+1,loss.item(),(z==vy).float().mean().item(),flush=True)
# Kuantisasi per tensor untuk distribusi offline.
weights=[]
for p in net.parameters():
    a=p.detach().numpy()
    scale=float(np.abs(a).max())/127
    weights.append([list(a.shape),scale,base64.b64encode(np.round(a/scale).astype('int8').tobytes()).decode()])
    p.data.copy_(torch.tensor(np.round(a/scale)*scale))
with torch.no_grad():
    z=net(vx).reshape(len(vx),1024,7).argmax(-1)
    fg=vy>0
    print('parameters',sum(p.numel() for p in net.parameters()),'int8 accuracy',(z==vy).float().mean().item(),'fg',(z[fg]==vy[fg]).float().mean().item())
(Path(__file__).resolve().parents[1]/'model'/'pixel.json').write_text(json.dumps(dict(names=names,weights=weights),separators=(',',':')))
