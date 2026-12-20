"""Close only isolated small, flat, star-shaped boundary loops on the online mesh."""
import numba
import numpy as np


@numba.njit(cache=True)
def boundary(ind, adj):
    n=len(ind)-1
    nxt=np.full(n,-1,np.int32)
    counts=np.zeros(n,np.int32)
    total=0
    for a in range(n):
        for j in range(ind[a],ind[a+1]):
            b=adj[j]
            for k in range(ind[b],ind[b+1]):
                if adj[k]==a:break
            else:
                total+=1
                counts[b]+=1
                nxt[a]=b if nxt[a]==-1 else -2
    rings=np.full((total//3+1,16),-1,np.int32)
    m=0
    for a in range(n):
        if nxt[a]<0:continue
        b=a
        for j in range(16):
            if counts[b]!=1 or nxt[b]<0:break
            rings[m,j]=b
            c=nxt[b]
            nxt[b]=-1
            b=c
            if b==a:
                if j>=2:m+=1
                break
        if m<len(rings):rings[m,:]=-1
    return rings[:m],total


def patch(v,f,c,ind,adj):
    loops,total=boundary(ind,adj)
    before=len(v)
    for count in range(3,17):
        idx=loops[(loops>=0).sum(1)==count,:count]
        if not len(idx):continue
        p=v[idx]
        mid=p.mean(1)
        q=p-mid[:,None]
        normals=np.cross(q,np.roll(q,-1,axis=1))
        axis=normals.sum(1)
        axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-9)
        safe=((np.linalg.norm(q,axis=2).max(1)<.085)&
              (abs((q*axis[:,None]).sum(2)).max(1)<.012)&
              ((normals*axis[:,None]).sum(2).min(1)>1.e-6))
        idx=idx[safe]
        if not len(idx):continue
        center=np.broadcast_to(np.arange(len(idx))[:,None]+len(v),idx.shape)
        new=np.stack((np.roll(idx,-1,axis=1),idx,center),2).reshape(-1,3)
        v=np.vstack((v,mid[safe]))
        c=np.vstack((c,c[idx].mean(1).astype(c.dtype)))
        f=np.vstack((f,new.astype(f.dtype)))
    return v,f,c,dict(loops=len(v)-before,boundary_edges=int(total),
                      remaining_edges=int(total-(len(f)-len(adj)//3)))
