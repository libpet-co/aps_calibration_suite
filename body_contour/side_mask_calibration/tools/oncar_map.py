# runs ON the car from stdin: listen only, compute in memory, print text only, no files
import os,time,json,collections
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import *
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
np.set_printoptions(precision=1,suppress=True,linewidth=190); np.seterr(all='ignore')
import warnings; warnings.filterwarnings('ignore')
NF=int(os.environ.get('NF','30')); rclpy.init(); n=Node('diag_ro_calc')
raw={k:[] for k in('left','right')}; tfs={}
def cb(k):
    def f(m):
        if len(raw[k])<NF: raw[k].append((m.header.frame_id,bytes(m.data)))
    return f
S=[n.create_subscription(PointCloud2,f'/sensing/lidar/{k}/pointcloud_raw_ex',cb(k),QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)) for k in raw]
def tf(m):
    for t in m.transforms: a=t.transform; tfs[t.child_frame_id]=(t.header.frame_id,[a.translation.x,a.translation.y,a.translation.z,a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w])
n.create_subscription(TFMessage,'/tf_static',tf,QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
t0=time.time()
while time.time()-t0<20 and min(len(v) for v in raw.values())<NF: rclpy.spin_once(n,timeout_sec=0.1)
def mat(v):
    x,y,z,w=v[3:]; T=np.eye(4); T[:3,:3]=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]; T[:3,3]=v[:3]; return T
def tob(f):
    T=np.eye(4)
    while f in tfs and f!='base_link': p,v=tfs[f]; T=mat(v)@T; f=p
    return T
dt=np.dtype({'names':['x','y','z','i','rt','ch','az','el','d'],'formats':['<f4','<f4','<f4','u1','u1','<u2','<f4','<f4','<f4'],'offsets':[0,4,8,12,13,14,16,20,24],'itemsize':32})
print(time.strftime('%F %T'),{k:len(v) for k,v in raw.items()})

for k,l in raw.items():
    T=tob(l[0][0]); s=1 if k=='left' else -1
    A=np.concatenate([np.frombuffer(b,dt) for f,b in l]); P=np.stack([A['x'],A['y'],A['z']],1).astype('f8'); r=np.linalg.norm(P,axis=1); val=np.isfinite(r)&(r>.01)
    az=np.degrees(A['az']); ch=A['ch'].astype(int)
    print('\n#####',k,'points',len(A),'valid %.1f%%'%(100*val.mean()),'return types',np.unique(A['rt'],return_counts=True),'az of invalid finite %.2f'%np.isfinite(az[~val]).mean())
    print(' nearest valid returns r mm pct',np.percentile(r[val]*1e3,[0,.01,.1,.5,1,2,5]).round(0))
    # structured index: column = azimuth step, row = channel; build azimuth of each column from valid pts
    h=96; cols=[]
    ang=np.arange(120,241,5); a360=az%360
    # elevation/azimuth of each channel is fixed: count expected firings from slots with finite azimuth
    def tab(name,fn,fmt):
        print(' ',name,'\n   ch\\az '+' '.join('%4d'%a for a in ang))
        for c in range(0,40,2):
            o=[]
            for a in ang:
                m=((ch==c)|(ch==c+1))&(abs(a360-a)<2.5); o.append(fn(m))
            print('   %4d   '%c+' '.join('   .' if not np.isfinite(x) else fmt%x for x in o))
    tab('valid returns per frame',lambda m:(m&val).sum()/NF,'%4.0f')
    tab('median measured range mm',lambda m:np.median(r[m&val])*1e3 if (m&val).sum()>5 else np.nan,'%4.0f')
    tab('median intensity',lambda m:np.median(A['i'][m&val]) if (m&val).sum()>5 else np.nan,'%4.0f')
    B=P@T[:3,:3].T+T[:3,3]
    tab('median |y| mm',lambda m:np.median(B[m&val][:,1]*s)*1e3 if (m&val).sum()>5 else np.nan,'%4.0f')
    tab('median z mm',lambda m:np.median(B[m&val][:,2])*1e3 if (m&val).sum()>5 else np.nan,'%4.0f')
