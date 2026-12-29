import sys,gzip,json; sys.path.insert(0,'tools')
from load import *
v='/home/qing/work/aps001-false-stop-20261224/web/vehicle-model/'; m=json.load(open(v+'model.json')); b=gzip.open(v+m['binary']).read()
V=np.frombuffer(b,'<f4',m['vertices']*3,m['position_offset']).reshape(-1,3).astype('f8'); F=np.frombuffer(b,'<u4',m['triangles']*3,m['index_offset']).reshape(-1,3)
D,meta,_,_=load('data/a1.npz'); np.set_printoptions(linewidth=200)
def cast(O,d,A,E1,E2,chunk=40):
    t=np.full(len(d),np.inf)
    for i in range(len(d)):
        P=np.cross(d[i],E2); det=(E1*P).sum(1); ok=abs(det)>1e-14; inv=np.where(ok,1/np.where(ok,det,1),0); T=O-A; u=(T*P).sum(1)*inv; Q=np.cross(T,E1); w=(Q@d[i])*inv; tt=(E2*Q).sum(1)*inv; h=ok&(u>=0)&(w>=0)&(u+w<=1)&(tt>.004)
        if h.any(): t[i]=tt[h].min()
    return t
for k in('right','left'):
    M=np.array(meta[k]['T']); R,O=M[:3,:3],M[:3,3]; a=np.concatenate([x[0] for x in D[k]]); P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); r=np.linalg.norm(P,axis=1); el=a['elevation'].astype('f8'); az=a['azimuth'].astype('f8')
    for name,q in(('cos/sin',np.c_[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]),('cos/-sin',np.c_[np.cos(el)*np.cos(az),-np.cos(el)*np.sin(az),np.sin(el)])):
        e=np.degrees(np.arccos(np.clip((q*P/r[:,None]).sum(1),-1,1))); 
        if np.median(e)<3: sign=1 if name=='cos/sin' else -1; print(k,name,'direction error deg median %.2f'%np.median(e))
    c=V[F].mean(1); near=np.linalg.norm(c-O,axis=1)<.75; T3=V[F[near]]; A=T3[:,0]; E1=T3[:,1]-A; E2=T3[:,2]-A; near_d=np.linalg.norm(T3.reshape(-1,3)-O,axis=1); print(' triangles near',near.sum(),'closest CAD vertex to lidar centre %.3f m'%near_d.min())
    els={ch:np.median(el[a['channel']==ch]) for ch in range(0,40,2) if (a['channel']==ch).any()}; ang=np.arange(120,241,5); print('   first CAD surface along ray, mm (. = free path to floor); columns az',ang)
    for ch,e in els.items():
        z=np.radians(ang); d=np.c_[np.cos(e)*np.cos(z),sign*np.cos(e)*np.sin(z),np.full(len(z),np.sin(e))]@R.T; t=cast(O,d,A,E1,E2); fl=np.where(d[:,2]<0,-O[2]/d[:,2],np.inf); vis=[]
        for j in range(len(z)):
            n=(a['channel']==ch)&(abs(np.degrees(az)%360-ang[j])<2.5); vis.append(n.sum()>10)
        print('   ch%2d '%ch+' '.join(('%4d'%(t[j]*1e3) if t[j]<fl[j] else '   .')+('' if vis[j] else 'x') .ljust(1) for j in range(len(z))))
