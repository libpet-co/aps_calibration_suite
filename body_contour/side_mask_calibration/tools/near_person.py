import subprocess,glob,os,numpy as np,datetime as D,concurrent.futures as F
base=os.path.expanduser('~/dashcam/dashcam/recordings_video2/segments/'); hk=D.timezone(D.timedelta(hours=8))
segs=[s for s in sorted(glob.glob(base+'20261228_*.mp4')) if s[-10:-4]>='091900']   # UTC names, from 16:56 HKT
W,H=160,120
def load(s):
    p=subprocess.run(['nice','-n','12','ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1','-skip_frame','nokey','-i',s,'-vf',f'scale={W}:{H},format=gray','-vsync','0','-f','rawvideo','-'],capture_output=True)
    a=np.frombuffer(p.stdout,np.uint8); return s,a[:len(a)//(W*H)*W*H].reshape(-1,H,W).astype('i2')
with F.ThreadPoolExecutor(6) as ex: R=list(ex.map(load,segs))
# picture is mirrored: image left = car left, right = car right; ignore overlays by differencing to the segment median
for s,a in R:
    if len(a)<5: print(os.path.basename(s),'no frames'); continue
    t0=D.datetime.strptime(os.path.basename(s)[:15],'%Y%m%d_%H%M%S').replace(tzinfo=D.timezone.utc).astimezone(hk)
    d=abs(a-np.median(a,axis=0))>28; o=[]
    for n,x0,x1 in(('车左',0,42),('车右',112,160),('车尾',42,112)):
        y0,y1=(0,34) if n=='车尾' else (0,118); f=d[:,y0:y1,x0:x1].mean((1,2)); t=np.nonzero(f>.05)[0]
        if len(t):
            g=np.split(t,np.nonzero(np.diff(t)>3)[0]+1); o+=[f'{n} {(t0+D.timedelta(seconds=2*int(q[0]))).strftime("%H:%M:%S")} {2*len(q)}s 最大{f[q].max():.0%}' for q in g if len(q)>=2]
    print(t0.strftime('%H:%M:%S'),len(a),'帧 |',' ; '.join(o) or '两侧无人停留')
