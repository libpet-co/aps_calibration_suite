import sys,json; sys.path.insert(0,'tools')
from load import *
D,meta,_,_=load('data/a1.npz'); g=json.load(open('plan/P0_now.json')); c=json.load(open('plan/self_band_geometry.aps016.candidate.json')); new=c['boxes'][len(g['boxes']):]
bg=[];hit=[]
inb=lambda P,b:(P[:,0]>=b[0])&(P[:,0]<b[1])&(P[:,1]>=b[2])&(P[:,1]<b[3])&(P[:,2]>=b[4])&(P[:,2]<b[5])
stat={}
for k,s in(('right',-1),('left',1)):
    b=g['bands'][k]
    for i,x in enumerate(D[k]):
        P=x[1]; I=x[0]['intensity'].astype('f4'); y=P[:,1]*s
        foot=(P[:,0]>=b[0])&(P[:,0]<=b[1])&(y>=.35)&(y<=.40)
        h=inb(P,b)&~((I<=8)&(P[:,2]<.15))
        for q in g['boxes']: h&=~inb(P,q)
        m=np.zeros(len(P),bool)
        for q in new: m|=inb(P,q)
        hit.append(np.c_[P[h],m[h]]); st=stat.setdefault(k,[0,0]); st[0]+=int(h.sum()); st[1]+=int((h&~m).sum())
        if 2<=i<10:
            r=(abs(P[:,0])<1.1)&(y>.3)&(y<1.1)&(P[:,2]<.13)&(P[:,2]>-.06)&~h; bg.append(np.c_[P[r],I[r],foot[r]])
A=np.concatenate(bg).astype('<f4'); H=np.concatenate(hit).astype('<f4'); A.tofile('web3d/bg.bin'); H.tofile('web3d/hit.bin')
json.dump(dict(bands=g['bands'],upper=g['upper_bands'],masks=g['boxes'],new=new,hits=stat,stops={'now':{'left':11,'right':19},'new':{'left':0,'right':0}},frames=len(D['right'])),open('web3d/wall.json','w'))
print(len(A),len(H),stat,len(D['right']),len(D['left']),'max hit z',H[:,2].max())
