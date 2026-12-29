# runs ON the car from stdin: listen only, compute in memory, print text only, no files
import os,time,json,collections
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import *
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
np.set_printoptions(precision=1,suppress=True,linewidth=190); np.seterr(all='ignore')
import warnings; warnings.filterwarnings('ignore')

rclpy.init(); n=Node('diag_ro_60s'); tfs={}; buf=collections.deque(); st=[]
from std_msgs.msg import String
def tf(m):
    for t in m.transforms: a=t.transform; tfs[t.child_frame_id]=(t.header.frame_id,[a.translation.x,a.translation.y,a.translation.z,a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w])
n.create_subscription(TFMessage,'/tf_static',tf,QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
n.create_subscription(String,'/aps_proximity_stop/state',lambda m:st.append(json.loads(m.data)),QoSProfile(depth=20,reliability=ReliabilityPolicy.BEST_EFFORT))
for k in('left','right'): n.create_subscription(PointCloud2,f'/sensing/lidar/{k}/pointcloud_raw_ex',lambda m,k=k:buf.append((k,m.header.frame_id,bytes(m.data))),QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT))
def mat(v):
    x,y,z,w=v[3:]; T=np.eye(4); T[:3,:3]=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]; T[:3,3]=v[:3]; return T
def tob(f):
    T=np.eye(4)
    while f in tfs and f!='base_link': p,v=tfs[f]; T=mat(v)@T; f=p
    return T
dt=np.dtype({'names':['x','y','z','i','rt','ch','az','el','d'],'formats':['<f4','<f4','<f4','u1','u1','<u2','<f4','<f4','<f4'],'offsets':[0,4,8,12,13,14,16,20,24],'itemsize':32})

print(time.strftime('%F %T')); R={'left':[],'right':[]}; H={'left':[],'right':[]}; t0=time.time()
while time.time()-t0<50:
    rclpy.spin_once(n,timeout_sec=0.05)
    while buf:
        k,f,b=buf.popleft()
        if 'base_link'!=tob(f)[1] if isinstance(tob(f),tuple) else False: continue
        T=tob(f); s=1 if k=='left' else -1; a=np.frombuffer(b,dt); P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); r=np.linalg.norm(P,axis=1); ok=np.isfinite(r)&(r>.05)&(r<2.2)
        B=P[ok]@T[:3,:3].T+T[:3,3]; y=B[:,1]*s; I=a['i'][ok].astype(float)
        lo=(B[:,0]>=-.4)&(B[:,0]<=.6)&(y>=.35)&(y<=.40)&(B[:,2]>=.065)&(B[:,2]<=.4); up=(B[:,0]>=-.4)&(B[:,0]<=.6)&(y>=.40)&(y<=.45)&(B[:,2]>=.4)&(B[:,2]<=1.764)
        g=lo&~((I<=8)&(B[:,2]<.15)); R[k].append((int(g.sum()),int(up.sum()),float(B[g][:,2].max()) if g.any() else 0))
        U=(B[g]-T[:3,3]); rr=np.linalg.norm(U,axis=1); fr=T[2,3]/np.maximum(-U[:,2]/rr,1e-3); H[k].append(np.c_[B[g],I[g],np.degrees(a['az'][ok][g])%360,rr,fr-rr])
for k in R:
    x=np.array(R[k]); h=np.concatenate(H[k]); print('\n',k,'frames',len(x),'| frames with >=15 band pts: %.0f%%'%(100*(x[:,0]>=15).mean()),'| band pts/frame pct',np.percentile(x[:,0],[0,50,100]),'| upper-band pts total',int(x[:,1].sum()),'| highest false pt mm: median %.0f max %.0f'%(np.median(x[:,2])*1e3,x[:,2].max()*1e3))
    print('  intensity pct',np.percentile(h[:,3],[0,10,50,90,100]),' reads short by mm pct',np.percentile(h[:,6],[0,10,50,90,100])*1e3,' z>=10cm pts',int((h[:,2]>=.1).sum()))
    hh=collections.Counter(zip((np.floor(h[:,0]/.05)*50).astype(int).tolist(),(np.floor(h[:,4]/10)*10).astype(int).tolist())); print('  (x mm bin, az bin): share',[(a,round(100*v/len(h),1)) for a,v in hh.most_common(8)])
    for z0 in(.075,.08,.085,.09,.10):
        c=[int((q[:,2]>=z0).sum()) for q in H[k]]; print('  band bottom %.0f mm -> frames >=15 pts %.1f%%'%(z0*1e3,100*np.mean(np.array(c)>=15)),end=';')
    for dz in(.005,.010,.017):
        c=[int((q[:,2]-dz>=.065).sum()) for q in H[k]]; print('\n  lidar height lowered %.0f mm -> frames >=15 pts %.1f%%'%(dz*1e3,100*np.mean(np.array(c)>=15)),end='')
print('\nguard state over run',collections.Counter((q['blocked'],q['reason']) for q in st).most_common(8))
