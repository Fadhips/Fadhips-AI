"""Conditional pixel diffusion. The training painter is not needed at inference."""
import torch, random, math, json, base64
from torch import nn
import numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
torch.manual_seed(130)
torch.set_num_threads(2)
rng=random.Random(130)
names='mobil robot ufo ikan hantu apel hati bintang bunga planet cangkir kepiting'.split()

def draw(k):
    im=Image.new('L',(32,32))
    d=ImageDraw.Draw(im)
    def box(x,y,u,v,c=3): d.rectangle((x,y,u,v),c)
    def oval(x,y,u,v,c=3): d.ellipse((x,y,u,v),c)
    def line(x,y,u,v,c=2,w=2):d.line((x,y,u,v),c,width=w)
    def poly(ps,c=3):d.polygon(ps,c)
    a,b=map(round,(rng.uniform(-1.5,1.5),rng.uniform(-1.5,1.5)))
    if k==0:
        poly([(4,17),(10+a,9+b),(20,9+b),(26,16)],3)
        poly([(8,16),(11+a,11+b),(19,11+b),(23,16)],1)
        box(15,10+b,16,16)
        d.rounded_rectangle((2,15,29,23),3,3)
        box(2,20,29,22,2);box(3,17,5,18,4);box(26,17,29,18,4)
        for x in (5,20):oval(x,19,x+6,25,1);oval(x+2,21,x+4,23,4)
    elif k==1:
        line(16,4,16,10,1);oval(14,2+b,18,6+b,4);box(2,13,29,20,2)
        d.rounded_rectangle((5-a,8,26+a,25),4,3)
        d.rounded_rectangle((7-a,11,24+a,20),3,1)
        for x in [10-a,20+a]:box(x,14+b,x+1,17+b,4)
        box(12,22,19,23,1)
        for x in (13,16,18):box(x,22,x,23,4)
    elif k==2:
        oval(8-a,5+b,23+a,20,3);oval(10-a,8+b,14-a,12+b,4)
        oval(2,14,29,25,1);oval(1,13,30,21,2);oval(3,13,28,17,3)
        for x in [5,11,17,23]:oval(x,17,x+2,19,4)
    elif k==3:
        poly([(19,16),(29,8+b),(29,23-b)],3);poly([(11,10),(17,4),(20,11)],2)
        oval(2,8-b,23+a,24+b,3);oval(5,11,10,16,4);box(6,12,8,14,1)
        poly([(12,16),(19,13),(18,19)],2)
        line(4,19,7,19,1,1)
    elif k==4:
        oval(6-a,4+b,25+a,24,4);box(6-a,14,25+a,24,4)
        for x in [6-a,13,19+a]:oval(x,21,x+6,27,4)
        for x in [10-a,19+a]:oval(x,12+b,x+2,17+b,1)
        oval(14,17,17,20,2)
    elif k==5:
        line(15,11,16+a,3,1);oval(16,2,23+a,6,2)
        oval(4-a,8+b,18,27,3);oval(12,8-b,27+a,27,3)
        oval(7-a,11+b,10-a,16+b,4)
    elif k==6:
        oval(3-a,5+b,16,18,3);oval(15,5+b,28+a,18,3)
        poly([(4-a,16),(15,27-b),(27+a,16),(21,10),(10,10)])
        box(7-a,9+b,9-a,12+b,4)
    elif k==7:
        pts=[]
        for i in range(10):
            angle=i*math.pi/5-math.pi/2+a*.08
            r=13 if i%2==0 else 6+b*.65
            pts.append((round(15.5+r*math.cos(angle)),round(16+r*math.sin(angle))))
        poly(pts);box(12,14,13,16,1);box(18,14,19,16,1)
    elif k==8:
        for i in range(6):
            ang=i*math.pi/3+a*.09
            x,y=round(15.5+8*math.cos(ang)),round(15.5+8*math.sin(ang))
            oval(x-5,y-5,x+5,y+5,3)
        oval(10-b,10-b,21+b,21+b,4);oval(14,14,17,17,2)
    elif k==9:
        oval(6-a,6-a,25+a,25+a,3);oval(10,10,13,13,4)
        line(2,21+b,29,10-b,1,5);line(2,20+b,29,9-b,4,2)
    elif k==10:
        oval(18,11,28+a,21,3);oval(20,13,26+a,19,0)
        d.rounded_rectangle((5,11+b,22,26),5,3);box(5,10+b,22,16,3)
        box(5,10+b,22,11+b,4);box(8,14+b,9,19+b,4)
        for i in (10,16):line(i,7+b,i+a,3,4,1)
        box(3,26,26,27,2)
    else:
        for x,sign in ((7,-1),(24,1)):
            for y in [17,20,23]:line(x,y,x+sign*5,y+2,2,1)
            line(x,16,x+sign*3,10,2,2);oval(x-4,5+b,x+3,12+b,3);box(x-1,5+b,x,8+b,0)
        oval(5-a,11,26+a,24,3)
        for x in (10,18):oval(x,10,14+x-10,15,4);box(x+1,11,x+2,13,1)
        line(14,19,17,19,1,1)
    if rng.random()<.5:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.array(im)
def dataset(n):
    ids=torch.arange(n)%len(names)
    z=torch.tensor(np.stack([draw(i%len(names)) for i in range(n)])).float().flatten(1)
    return torch.cat([(z>0).float()*2-1,(z-2.5)/1.5*(z>0)],1),nn.functional.one_hot(ids,len(names)).float()*9
x,y=dataset(6000)
vx,vy=dataset(600)
net=nn.Sequential(nn.Linear(2048+12+4,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,2048))
opt=torch.optim.AdamW(net.parameters(),lr=.0018)
def noisy(x,y,t):
    a=t*math.pi/2
    z=x*a.cos()+torch.randn_like(x)*a.sin()
    return torch.cat([z,y,a.sin()*4,a.cos()*4,(2*a).sin()*4,(2*a).cos()*4],1)
steps=3000
for i in range(1,steps+1):
    idx=torch.randint(len(x),(64,))
    target=x[idx]
    t=torch.rand(len(idx),1)
    est=net(noisy(target,y[idx],t))
    loss=(est-target).square().mean()
    opt.param_groups[0]['lr']=.00008+.0017*(1+math.cos(i*math.pi/steps))/2
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i%250==0:
        with torch.no_grad():
            val=(net(noisy(vx,vy,torch.rand(len(vx),1)))-vx).square().mean().item()
        print(i,loss.item(),val,flush=True)
weights=[]
for p in net.parameters():
    ar=p.detach().numpy()
    scale=float(abs(ar).max())/32767
    weights.append([scale,base64.b64encode(np.round(ar/scale).astype('<i2').tobytes()).decode()])
print('parameters',sum(p.numel() for p in net.parameters()))
(Path(__file__).resolve().parents[1]/'model'/'diffusion.json').write_text(json.dumps(dict(names=names,weights=weights),separators=(',',':')))
