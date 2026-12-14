"""Extract the CC0 MakeHuman right arm; usage: build_arm.py source-dir (NumPy required)."""
import json, struct, sys
from pathlib import Path
import numpy as np
src, out = Path(sys.argv[1]), Path(__file__).parent
v, faces, group = [], [], ''
with (src/'base.obj').open() as f:
    for line in f:
        match line.split():
            case ['v', *p]: v.append(list(map(float,p)))
            case ['g', g]: group=g
            case ['f', *p] if group=='body': faces.append([int(q.split('/')[0])-1 for q in p])
r=json.loads((src/'default.mhskel').read_text()); w=json.loads((src/'default_weights.mhw').read_text())['weights']
v=np.array(v); names=['upperarm01.R','upperarm02.R','lowerarm01.R','lowerarm02.R','wrist.R']
names += [f'metacarpal{i}.R' for i in range(1,5)] + [f'finger{i}-{j}.R' for i in range(1,6) for j in range(1,4)]
heads=np.array([v[r['joints'][r['bones'][n]['head']]].mean(0) for n in names]); tails=np.array([v[r['joints'][r['bones'][n]['tail']]].mean(0) for n in names])
norm=lambda a:a/np.linalg.norm(a)
z=-norm(heads[names.index('finger3-1.R')]-heads[4]); x=heads[names.index('finger2-1.R')]-heads[names.index('finger5-1.R')];x=norm(x-z*np.dot(x,z)); y=np.cross(z,x)
rot=np.array([x,y,z]); origin=heads[4].copy(); v=(v-origin)@rot.T*.115; heads=(heads-origin)@rot.T*.115; tails=(tails-origin)@rot.T*.115
weights=np.zeros((len(v),len(names)))
for i,n in enumerate(names):
    for j,a in w.get(n,[]): weights[j,i]=a
tris=np.array([[f[0],f[j],f[j+1]] for f in faces if all(weights[k].sum()>.85 for k in f) for j in range(1,len(f)-1)])
normals=np.zeros_like(v); n=np.cross(v[tris[:,1]]-v[tris[:,0]],v[tris[:,2]]-v[tris[:,0]])
for k in range(3):np.add.at(normals,tris[:,k],n)
normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-30)
with (out/'arm.bin').open('wb') as f:
    for i in tris.ravel():
        js=np.argsort(weights[i])[-4:]; ws=weights[i,js]; ws/=ws.sum()
        f.write(struct.pack('<6f4B4f',*v[i],*normals[i],*js,*ws))
with (out/'arm.toml').open('w') as f:
    for i,n in enumerate(names):
        parent=r['bones'][n]['parent']; parent=names.index(parent) if parent in names else -1
        f.write(f'[[bone]]\nname = "{n}"\nparent = {parent}\nhead = {heads[i].tolist()}\ntail = {tails[i].tolist()}\n')
print(len(names),'bones;',len(tris),'triangles;',len(tris)*3*44,'bytes')
