import sys; sys.path.insert(0,'tools')
from load import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as L
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'); plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
BG='#191919'; INK='#f2f2f2'; SUB='#a8a8a8'; OR='#e76624'
cm=L.from_list('b',['#0e3d7e','#1757ac','#2370cd','#338ced','#6aabf1','#9dc8f7','#cce3fd','#ffffff'])
D,meta,_,_=load('data/a1.npz')
def today(k,s):
    a=np.concatenate([x[0]['intensity'] for x in D[k]]).astype(float); B=np.concatenate([x[1] for x in D[k]]); return B[:,0],B[:,1]*s,B[:,2],a
r=np.load('/home/qing/work/aps017-false-brake-20261221/raw_016.npz')['self']
sets=[('今天 17:41，016 右雷达',*today('right',-1),True),('12 月 21 日，换了地点，还是 016 右雷达',r[:,0],-r[:,1],r[:,2],r[:,3],True),('今天 17:41，016 左雷达（对照）',*today('left',1),False)]
fig=plt.figure(figsize=(18,15.2),facecolor=BG); gs=fig.add_gridspec(4,1,height_ratios=[1,1,1,.95],left=.06,right=.9,top=.895,bottom=.06,hspace=.42)
fig.text(.06,.962,'“亮条纹”是什么：右雷达看车边地面时，有两条地方反光特别强',color=INK,fontsize=25,weight='bold')
fig.text(.06,.932,'前三张是从上往下看车边的地面。每个小点是一次雷达测量，越白表示反光越强；橙色点是被当成障碍物、让车停下的误检点',color=SUB,fontsize=16)
for i,(t,X,Y,Z,I,st) in enumerate(sets):
    ax=fig.add_subplot(gs[i],facecolor=BG); m=(X>-.72)&(X<.22)&(Y>.33)&(Y<.525)&(abs(Z)<.12); o=np.argsort(I[m]); sc=ax.scatter(X[m][o]*100,Y[m][o]*100,c=I[m][o],s=5,cmap=cm,vmin=0,vmax=230,lw=0)
    h=(X>=-.4)&(X<=.6)&(Y>=.35)&(Y<=.40)&(Z>=.065)&(Z<=.4)&((I>8)|(Z>.15))&(X<.22)
    ax.scatter(X[h]*100,Y[h]*100,s=13,c=OR,lw=0,label='误检点')
    ax.plot([-40,22],[35,35],color=INK,lw=1.2,ls=(0,(5,4))); ax.plot([-40,22],[40,40],color=INK,lw=1.2,ls=(0,(5,4))); ax.plot([-40,-40],[35,40],color=INK,lw=1.2,ls=(0,(5,4)))
    ax.set_xlim(-72,22); ax.set_ylim(52.5,31.2); ax.set_title(t,loc='left',color=INK,fontsize=18,pad=9)
    ax.plot(-27.6,32.3,marker='v',ms=14,color=INK); ax.text(-26.3,32.9,'雷达在这上方',color=INK,fontsize=13,va='center')
    ax.text(21.5,34.5,'虚线框内是空气墙',color=INK,fontsize=13,ha='right',va='bottom')
    if st:
        if i==0: ax.annotate('空洞：没有回波',(-38.5,37.6),(-56,34.2),color=INK,fontsize=14,ha='center',va='center',arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.6),bbox=dict(boxstyle='round,pad=.25',fc=BG,ec='none',alpha=.85))
        for x,n in((-37.5,'亮条纹 1' if i==0 else '条纹 1（不明显）'),(-17.3,'亮条纹 2')): ax.annotate(n,(x,46.4),(x,51.3),color=INK,fontsize=17,weight='bold',ha='center',va='center',arrowprops=dict(arrowstyle='-|>',color=INK,lw=2),bbox=dict(boxstyle='round,pad=.25',fc=BG,ec='none',alpha=.85))
    else: ax.text(-27.6,50.6,'同一种地面，没有亮条纹；雷达正下方很多点收不到回波',color=INK,fontsize=15,ha='center',bbox=dict(boxstyle='round,pad=.25',fc=BG,ec='none',alpha=.85))
    ax.set_ylabel('离车中线 (cm)',color=SUB,fontsize=13); ax.set_xlabel('车尾  ←   前后位置 (cm)   →  车头',color=SUB,fontsize=13); ax.tick_params(colors=SUB,labelsize=12); [q.set_visible(False) for q in ax.spines.values()]
ca=fig.add_axes([.92,.42,.013,.4]); cb=fig.colorbar(sc,cax=ca); cb.outline.set_visible(False); ca.tick_params(colors=SUB,labelsize=12); ca.set_title('反光强度',color=INK,fontsize=14,pad=10)
ax=fig.add_subplot(gs[3],facecolor=BG); _,X,Y,Z,I,_=sets[0]; m=(X>-.72)&(X<.22)&(Y>.35)&(Y<.40)&(Z<.12)&(Z>-.04); o=np.argsort(I[m]); ax.scatter(X[m][o]*100,Z[m][o]*100,c=I[m][o],s=7,cmap=cm,vmin=0,vmax=230,lw=0)
h=m&(X>=-.4)&(Z>=.065); ax.scatter(X[h]*100,Z[h]*100,s=13,c=OR,lw=0)
ax.axhline(6.5,color=INK,lw=1.4,ls=(0,(5,4))); ax.text(21.5,6.8,'空气墙下沿 6.5 cm，超过的点够多就停车',color=INK,fontsize=14,ha='right'); ax.axhline(0,color=SUB,lw=1); ax.text(21.5,-.5,'真实地面 0 cm',color=SUB,fontsize=14,ha='right',va='top')
ax.text(-46,8.6,'误检点（橙色）：条纹处的地面\n被读高到 6.5–9 cm',color=INK,fontsize=14,ha='right',va='center'); ax.annotate('',(-34.6,7.9),(-45.4,8.6),arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.6))
ax.set_title('今天的右雷达，从侧面看空气墙位置的地面高度：反光越强的地方，地面被读得越高',loc='left',color=INK,fontsize=18,pad=9)
ax.set_xlim(-72,22); ax.set_ylim(-2.5,10.5); ax.set_ylabel('读出的高度 (cm)',color=SUB,fontsize=13); ax.set_xlabel('车尾  ←   前后位置 (cm)   →  车头',color=SUB,fontsize=13); ax.tick_params(colors=SUB,labelsize=12); [q.set_visible(False) for q in ax.spines.values()]
plt.savefig('photos/亮条纹_点云图.png',dpi=80,facecolor=BG)
