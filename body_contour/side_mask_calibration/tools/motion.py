import rclpy,time,json,math,collections
from rclpy.node import Node
from rclpy.qos import *
from nav_msgs.msg import Odometry
from std_msgs.msg import String
rclpy.init(); n=Node('diag_ro_motion'); o=[]; st=[]
q=QoSProfile(depth=20,reliability=ReliabilityPolicy.BEST_EFFORT)
n.create_subscription(Odometry,'/localization/kinematic_state',lambda m:o.append((time.time(),m.pose.pose.position.x,m.pose.pose.position.y,m.pose.pose.position.z,m.pose.pose.orientation,m.twist.twist.linear.x)),q)
n.create_subscription(String,'/aps_proximity_stop/state',lambda m:st.append(json.loads(m.data)),q)
t=time.time()
while time.time()-t<10: rclpy.spin_once(n,timeout_sec=0.1)
if o:
    a=o[-1]; Q=a[4]; print('pose x %.2f y %.2f z %.2f yaw %.1f v %.3f moved %.3f m'%(a[1],a[2],a[3],math.degrees(math.atan2(2*(Q.w*Q.z+Q.x*Q.y),1-2*(Q.y**2+Q.z**2))),a[5],math.hypot(a[1]-o[0][1],a[2]-o[0][2])))
    print('pitch %.2f roll %.2f'%(math.degrees(math.asin(max(-1,min(1,2*(Q.w*Q.y-Q.z*Q.x))))),math.degrees(math.atan2(2*(Q.w*Q.x+Q.y*Q.z),1-2*(Q.x**2+Q.y**2)))))
print(collections.Counter((s['blocked'],s['reason']) for s in st))
for k,v in (st[-1]['last_band_hits'].items() if st else []): print(k,v['layer'],v['region'],v['inband_count'],time.strftime('%H:%M:%S',time.localtime(v['stamp_ns']/1e9)),[round(v[c],3) for c in 'xyz'])
