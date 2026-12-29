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


print(time.strftime('%F %T')); t0=time.time(); from collections import defaultdict
Z0=[.065,.075,.08,.085,.09,.10]; RES={(k,z,mode):[] for k in('left','right') for z in Z0 for mode in('all','near')}; CNT=defaultdict(int); OUT=defaultdict(list); real=defaultdict(int); LAST={}
BX=[[.48,.62,.349,.362,.06,.215],[.37,.66,.33,.362,.14,.23]]
def cl(p,req):
    if len(p)<req: return False
    d=((p[:,None]-p[None])**2).sum(2)<=.05**2; return bool((d.sum(1)>=req).any())
while time.time()-t0<50:
    rclpy.spin_once(n,timeout_sec=0.05)
    while buf:
        k,f,b=buf.popleft(); T=tob(f); s=1 if k=='left' else -1; a=np.frombuffer(b,dt); P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); r=np.linalg.norm(P,axis=1); ok=np.isfinite(r)&(r>.05)&(r<2.2)
        B=P[ok]@T[:3,:3].T+T[:3,3]; B[:,1]*=s; I=a['i'][ok]; x,y,z=B.T; keep=~((I<=8)&(z<.15))
        for q in BX: keep&=~((x>=q[0])&(x<q[1])&(y>=q[2])&(y<q[3])&(z>=q[4])&(z<q[5]))
        inx=(x>=-.4)&(x<=.6)&keep; lo=inx&(y>=.35)&(y<=.40)&(z>=.065)&(z<=.4); up=inx&(y>=.40)&(y<=.45)&(z>=.4)&(z<=1.764); ou=int(((x>=-.4)&(x<=.6)&(y>=.40)&(y<=.55)&(z>=.06)&(z<=.4)).sum()); OUT[k].append(ou); CNT[k]+=1
        person=cl(B[up],2) or cl(B[lo&(z>=.12)],2); real[k]+=person
        for z0 in Z0:
            for mode in('all','near'):
                g=lo&((z>=z0) if mode=='all' else ((z>=z0)|(x>=.15))); p=B[g|up]
                hit=cl(p[p[:,2]>=.10],2) or cl(p,2 if ou>=10 else 15); RES[k,z0,mode].append((hit,person))
for k in('left','right'):
    print('\n',k,'frames',CNT[k],'| frames with something tall (person etc.)',real[k],'| outer support count pct',np.percentile(OUT[k],[0,50,90,100]),'| >=10: %.1f%%'%(100*np.mean(np.array(OUT[k])>=10)))
    for z0 in Z0:
        o=[]
        for mode in('all','near'):
            h=np.array(RES[k,z0,mode]).astype(bool); c=h[:,0].copy(); c[1:]&=h[:-1,0]; c[0]=False; o.append('%5.1f%% (without tall-object frames %5.1f%%)'%(100*c.mean(),100*(c&~h[:,1]).mean()))
        print('  band bottom %5.1f cm: blocked frames, whole length'%(z0*100),o[0],'| only x<0.15',o[1])
