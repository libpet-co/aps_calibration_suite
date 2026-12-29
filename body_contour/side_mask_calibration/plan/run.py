import sys,struct,json,glob,subprocess,collections,numpy as np; sys.path.insert(0,'tools')
from load import load
buf={}
def add(ds,s,seq,t,P,I):
    k=(P[:,0]>-.6)&(P[:,0]<.8)&(abs(P[:,1])<.7)&(P[:,2]>-.2)&(P[:,2]<1.8); P=P[k]; I=I[k]; buf.setdefault(ds,[]).append(struct.pack('<iiqii',s,len(P),t,seq,0)+np.c_[P,I].astype('<f4').tobytes())
D,meta,_,_=load('data/a1.npz')
for s,k in enumerate(('left','right')):
    for a,B,ts,_ in D[k]: add('016 today 17:41 '+k,s,s,ts,B,a['intensity'])
d=np.load('/home/qing/work/aps017-false-brake-20261221/rec016_a.npz'); o=np.r_[0,np.cumsum(d['n'])]; p=d['p']
for i in range(len(d['n'])): add('016 12-21 14:14 right',1,2,int(d['t'][i]),p[o[i]:o[i+1],:3]/1e4,p[o[i]:o[i+1],3])
for q,f in enumerate(sorted(glob.glob('/home/qing/work/aps017-false-brake-20261221/snaps/*.npz'))):
    z=np.load(f); m=json.loads(str(z['meta'])); h=f[-10:-4]
    for s,k in enumerate(('left','right')):
        for x in sorted((x for x in m['frames'] if x['sensor']==k),key=lambda x:x['stamp_ns']): add('017 12-21 '+('10h' if h<'11' else '11h sun'),s,100+q,x['stamp_ns'],z[x['key']]/1000.,z[x['key']+'_i'])
# synthetic objects ray-cast into today's full scans
rng=np.random.default_rng(0); OB=[]
def slab(O,U,lo,hi):
    with np.errstate(all='ignore'): a=(lo-O)/U; b=(hi-O)/U
    t0=np.minimum(a,b).max(1); t1=np.maximum(a,b).min(1); return np.where((t1>=t0)&(t0>.05),t0,np.inf)
seq=1000
for s,k in enumerate(('left','right')):
    T=np.array(meta[k]['T']); O=T[:3,3]; sg=1 if s==0 else -1
    for h in(.07,.08,.09,.10,.12,.15):
        for xc in(-.35,-.28,-.20,-.05,.08,.25,.45):
            seq+=1; OB.append((seq,k,h,xc))
            for i in(0,1,0,1):
                a,B,ts,_=D[k][i]; U=B-O; r=np.linalg.norm(U,axis=1); U=U/r[:,None]; y=sorted((sg*.36,sg*.46)); t=slab(O,U,np.array([xc-.05,y[0],0]),np.array([xc+.05,y[1],h])); hit=t<r+.10; hit&=np.isfinite(t)
                P=B.copy(); P[hit]=O+U[hit]*(t[hit]+rng.normal(0,.004,hit.sum()))[:,None]; I=a['intensity'].astype(float).copy(); I[hit]=np.maximum(I[hit],15)
                n=len(buf.get('obj',[])); add('obj',s,seq,10**9+n*10**8,P,I)
res={}
G=[(g,8) for g in('P0_now','P1_bottom7.5','P1_bottom8.0','P1_bottom8.5','P1_bottom9.0','P2_nearbox8.0','P2_nearbox8.5','P2_nearbox9.0','P2_nearbox9.5','P3_hitspots9.0')]+[('P0_now',10)]
for g,li in G:
    out={}
    for ds,b in buf.items():
        r=subprocess.run(['plan/replay',f'plan/{g}.json',str(li)],input=b''.join(b),capture_output=True); 
        if r.returncode or r.stderr: print(g,r.stderr.decode()[:200])
        out[ds]=[l.split() for l in r.stdout.decode().splitlines()]
    print(f'\n== {g} lowI<={li}')
    for ds in buf:
        if ds=='obj': continue
        L=out[ds]; print(f'   {ds}: stop frames {sum(l[3]=="1" for l in L)}/{len(L)}  max hit z %.3f'%max([float(l[7]) for l in L if l[3]=='1'] or [0]), dict(collections.Counter(l[4] for l in L if l[3]=='1')))
    det={int(l[0]) for l in out['obj'] if l[3]=='1' and abs(float(l[5])-next(o[3] for o in OB if o[0]==int(l[0])))<.09}
    print('   object 10 cm wide detected / 14 places, by height cm:',{int(h*100):sum(o[0] in det for o in OB if o[2]==h) for h in(.07,.08,.09,.10,.12,.15)}, ' missed at >=10cm:',[(o[1],o[2],o[3]) for o in OB if o[2]>=.10 and o[0] not in det][:8])
