"""Train four public proxy codebooks; no private data or secret codebook access."""
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans

ROOT=Path(__file__).resolve().parent
def main():
    path=ROOT/'public/proxy_codebooks.npz'
    if path.exists():raise RuntimeError('refusing to overwrite existing proxy cache')
    x=np.load(ROOT/'public/train_vectors.npy').astype(np.float32)
    c=np.empty((4,8,2,50,32),dtype=np.float32)
    for k in range(4):
        for u in range(8):
            for s in range(2):
                z=x[:,(2*u+s)*32:(2*u+s+1)*32]
                c[k,u,s]=KMeans(n_clusters=50,n_init=1,max_iter=40,random_state=1000+100*k+2*u+s).fit(z).cluster_centers_
        print('proxy_complete',k,flush=True)
    np.savez_compressed(path,centers=c,seeds=np.arange(4)*100+1000)
if __name__=='__main__':main()
