"""Re-fit the embedded rig poses with NumPy/SciPy; no runtime dependency."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, tomllib, sys
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares, brentq
from pathlib import Path
root=Path(__file__).parent
b=tomllib.loads((root/'arm.toml').read_text())['bone'];h=np.array([x['head'] for x in b]);t=np.array([x['tail'] for x in b]);parent=np.array([x['parent'] for x in b]);axis=np.cross(t-h,[0,1,0]);axis/=np.linalg.norm(axis,axis=1)[:,None]
d=np.fromfile(root/'arm.bin',dtype=[('p','<f4',3),('n','<f4',3),('j','u1',4),('w','<f4',4)])
pads=[];normals=[]
for j in [11,14,17,20,23]:
 mask=np.sum(d['w']*(d['j']==j),axis=1)>.75
 v=d['p'][mask];n=d['n'][mask];v,idx=np.unique(v,axis=0,return_index=True);n=n[idx]
 q=np.argsort(v[:,1])[-6:];pads.append(v[q].mean(0));normals.append(n[q].mean(0)/np.linalg.norm(n[q].mean(0)))
pads=np.array(pads);normals=np.array(normals)
verts,vi=np.unique(d['p'],axis=0,return_index=True);d=d[vi];use=(verts[:,2]<.025);d=d[use];verts=verts[use];points=np.c_[verts,np.ones(len(verts))]
def fk(a):
 m=np.tile(np.eye(4),(24,1,1))
 for i in range(9,24):
  f,j=divmod(i-9,3);q=R.from_rotvec(axis[i]*a[f*4+j]).as_matrix()
  if j==0:q=R.from_rotvec(np.array([0,1,0])*a[f*4+3]).as_matrix()@q
  if i==9:q=R.from_rotvec((t[i]-h[i])/np.linalg.norm(t[i]-h[i])*a[20]).as_matrix()@q
  m[i,:3,:3]=q;m[i,:3,3]=h[i]-q@h[i];m[i]=m[parent[i]]@m[i]
 return m

def fit(r):
    # Pad surfaces lie on opposing sides; the middle finger provides a third contact.
    u=np.array([[.65,0,.760],[.20,0,-.980],[-.65,0,-.760]])
    lo=np.array([0,0,0,-.35]*5+[-2., .015,.045,-.155]);hi=np.array([1.45,1.7,1.4,.35]*5+[0., .055,.085,-.100]);lo[3]=-.9;hi[3]=.9
    start=np.array([.3,.5,.3,0,.5,.7,.4,0,.6,.9,.5,0,.4,.6,.4,0,.3,.5,.3,0,-1.2,.035,.060,-.125])
    def residual(x):
     m=fk(x[:21]);c=x[21:];tip=np.einsum('nij,nj->ni',m[[11,14,17],:3,:3],pads[:3])+m[[11,14,17],:3,3]
     n=np.einsum('nij,nj->ni',m[[11,14,17],:3,:3],normals[:3]);contact=(tip-(c+r*u))/.003
     ns=(n+u)*.7
     skin=np.einsum('vi,vijk->vjk',d['w'],m[d['j']]);v=np.einsum('vij,vj->vi',skin,points)[:,:3]
     # Cylinder and supporting console plane (2 mm clearance); exclude intended pad contacts from clearance.
     radial=np.linalg.norm((v-c)[:,[0,2]],axis=1);depth=r-radial
     coll=np.minimum(depth, np.minimum(v[:,1]-(c[1]-.010),c[1]+.010-v[:,1]))
     floor=np.maximum(v[:,1]-(c[1]+.010),0)/.003
     penalty=np.maximum(coll-.001,0)/.002
     prior=(x[:21]-start[:21])*.05
     coupling=np.array([x[f*4+2]-.65*x[f*4+1] for f in range(1,5)])*.8
     return np.r_[contact.ravel(),ns.ravel(),penalty,floor,prior,coupling]
    sol=least_squares(residual,start,bounds=(lo,hi),max_nfev=160,diff_step=1e-4,ftol=1e-7)
    return sol.x[21:].tolist(),sol.x[:21].tolist()

if __name__ == '__main__':
    text='# Fitted to arm.bin with joint limits, console clearance and three fingertip contacts.\n'
    text+='pads = '+repr(pads.tolist())+'\n'
    if '--finger-only' in sys.argv:
        old=tomllib.loads((root/'grips.toml').read_text())
        fits=[(old[name]['center'],old[name]['angles']) for name in ['small','large']]
    else:
        with ProcessPoolExecutor(max_workers=2) as pool: fits=list(pool.map(fit,[.016,.023]))
    for name,(center,angles) in zip(['small','large'],fits):
        text+=f'\n[{name}]\ncenter = {center}\nangles = {angles}\n'
    for kind,finger,pitch in [('button',1,.05),('ball',2,.48)]:
        a=np.array([.12,.18,.12,0,.55,.85,.5,0,.55,.85,.5,0,.55,.85,.5,0,.55,.85,.5,0,-.3]);a[finger*4:finger*4+3]=[.08,.08,.04]
        if kind=='ball':a[4:7]=[.12,.10,.08]
        else:a=np.array([0,.05,.03,.1, .35,.30,.18,0, .10,.16,.10,0, .13,.20,.13,0, .18,.25,.16,0, -.3])
        m=fk(a);skin=np.einsum('vi,vijk->vjk',d['w'],m[d['j']]);v=np.einsum('vij,vj->vi',skin,points)[:,:3];q=R.from_rotvec([pitch,0,0]).as_matrix()
        tip=np.sum(d['w']*(d['j']==11+finger*3),axis=1)>.999
        idx=np.where(tip)[0][np.argmax((v[tip]@q.T)[:,1])]
        text+=f'\n[{kind}]\npitch = {pitch}\ncenter = {v[idx].tolist()}\nangles = {a.tolist()}\n'
        if kind=='button':
            # A 2.5 mm press comes from the index MCP, with the wrist stationary.
            pad=verts[idx];center=v[idx]
            def depth(delta):
                pressed=a.copy();pressed[4]+=delta
                moved=fk(pressed)[14]@np.r_[pad,1]
                return (q@(moved[:3]-center))[1]-.0025
            press=brentq(depth,0,.15)
            text+=f'pad = {pad.tolist()}\npress = {press}\n'
    (root/'grips.toml').write_text(text)
