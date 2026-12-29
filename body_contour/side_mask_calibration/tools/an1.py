import sys,json,collections; sys.path.insert(0,'tools')
from load import *
D,meta,st,tf=load(sys.argv[1]); np.set_printoptions(precision=3,suppress=True,linewidth=160)
for k,m in meta.items():
    T=np.array(m['T']); print(k,'pos',T[:3,3],'z-axis',T[:3,2],'x-axis',T[:3,0])
for t,s in st: 
    j=json.loads(s); print(j['reason'],j['bands'],j['sun_floor'],{k:(v['layer'],v['inband_count'],v['outer_count'],round(v['x'],3),round(v['y'],3),round(v['z'],3)) for k,v in j['last_band_hits'].items() if k in('left','right')})
for k in D:
    A=[];
    for side,s in(('L',1),('R',-1)):
        rows=[]
        for i,(a,B,ts,idx) in enumerate(D[k]):
            y=B[:,1]*s; lo=(B[:,0]>=-.4)&(B[:,0]<=.6)&(y>=.35)&(y<=.40)&(B[:,2]>=.065)&(B[:,2]<=.4)
            rows.append(lo)
        n=[int(r.sum()) for r in rows]
        if sum(n)==0: continue
        a=np.concatenate([D[k][i][0][r] for i,r in enumerate(rows)]); B=np.concatenate([D[k][i][1][r] for i,r in enumerate(rows)])
        print(f'\n{k} lidar, {side} lower band: per-frame',n)
        print(' x pct',np.percentile(B[:,0],[0,10,50,90,100]),' |y|',np.percentile(abs(B[:,1]),[0,10,50,90,100]),'\n z',np.percentile(B[:,2],[0,10,50,90,99,100]),' int',np.percentile(a['intensity'],[0,10,50,90,100]),' dist',np.percentile(a['distance'],[0,10,50,90,100]))
        print(' channels',sorted(collections.Counter(a['channel'].tolist()).items())[:40]); print(' z>=.10:',int((B[:,2]>=.10).sum()))
