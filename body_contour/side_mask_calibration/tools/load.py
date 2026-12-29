import numpy as np, json
def load(p):
    z=np.load(p,allow_pickle=False); meta=json.loads(str(z['meta'])); st=json.loads(str(z['states'])); tf=json.loads(str(z['tfs'])); D={}
    for k,m in meta.items():
        T=np.array(m['T']); L=[]
        for i in range(m['n']):
            a=z[f'{k}_{i}']; P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); L.append((a,P@T[:3,:3].T+T[:3,3],int(z[f'{k}_{i}_ts']),z[f'{k}_{i}_idx']))
        D[k]=L
    return D,meta,st,tf
