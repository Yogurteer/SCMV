import hashlib, json, os, time
import numpy as np
from common import *

def image_transform(images,angles,dxs,dys):
    """Bilinear rotation about image centre, integer translation, zero border."""
    out=np.empty_like(images);yy,xx=np.meshgrid(np.arange(28),np.arange(28),indexing='ij')
    for angle,dx,dy in sorted(set(zip(angles.tolist(),dxs.tolist(),dys.tolist()))):
        ids=np.flatnonzero((angles==angle)&(dxs==dx)&(dys==dy));theta=np.deg2rad(angle)
        xt=xx-13.5-dx;yt=yy-13.5-dy
        sx=np.cos(theta)*xt+np.sin(theta)*yt+13.5
        sy=-np.sin(theta)*xt+np.cos(theta)*yt+13.5
        x0=np.floor(sx).astype(int);y0=np.floor(sy).astype(int);fx=sx-x0;fy=sy-y0
        vals=np.zeros((len(ids),28,28),dtype=np.float64)
        for ax,ay,weight in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
            xi=x0+ax;yi=y0+ay;valid=(xi>=0)&(xi<28)&(yi>=0)&(yi<28)
            vals+=images[ids][:,np.clip(yi,0,27),np.clip(xi,0,27)]*weight[None]*valid[None]
        out[ids]=np.clip(np.rint(vals),0,255).astype(np.uint8)
    return out

def main():
    start=time.perf_counter();data=np.load(ROOT/'inputs/mnist_original.npz')
    x=data['x_train'];y=data['y_train'];rng=np.random.default_rng(CFG['dataset_seed'])
    selected=np.concatenate([rng.permutation(np.flatnonzero(y==c))[:1000] for c in range(10)])
    selected=selected[rng.permutation(len(selected))]
    available=np.setdiff1d(np.arange(60000),selected);available=available[rng.permutation(len(available))]
    assert not np.intersect1d(selected,available).size
    perm=Stream(hashlib.sha256(b'SCMV/MNIST/public-pixel-permutation/20261110').digest()).permutation(784)
    np.save(ROOT/'public/pixel_permutation.npy',perm)
    np.save(ROOT/'public/train_images.npy',x[selected]);np.save(ROOT/'public/train_source_ids.npy',selected)
    np.save(ROOT/'public/train_vectors.npy',normalize(x[selected],perm))
    train_hash=sha_file(ROOT/'public/train_vectors.npy')
    CFG['train_sha256']=train_hash;CFG['numpy_version']=np.__version__
    CFG['training_fixed_threads']=CFG['threads'];CFG['codebook_randomness']='AES256 stream from HMAC(msk,canonical pp_cb digest)'
    json_write(ROOT/'public/config.json',CFG)
    n=CFG['N'];images=np.lib.format.open_memmap(ROOT/'inputs/db_images.npy',mode='w+',dtype=np.uint8,shape=(n,28,28))
    db=np.lib.format.open_memmap(ROOT/'inputs/db.npy',mode='w+',dtype=np.float64,shape=(n,784))
    qb=np.lib.format.open_memmap(ROOT/'inputs/db_quantized.npy',mode='w+',dtype=np.int16,shape=(n,784))
    provenance=[];seen=set();accepted=0;rejected=0
    def accept(batch,source_ids,angles,dxs,dys):
        nonlocal accepted,rejected
        vectors=normalize(batch,perm);quant=quantize(vectors)
        for j in range(len(batch)):
            digest=hashlib.sha256(quant[j].tobytes()).digest()
            if digest in seen:rejected+=1;continue
            seen.add(digest);images[accepted]=batch[j];db[accepted]=vectors[j];qb[accepted]=quant[j]
            provenance.append((int(source_ids[j]),int(y[source_ids[j]]),int(angles[j]),int(dxs[j]),int(dys[j])))
            accepted+=1
            if accepted==n:return
    for lo in range(0,len(available),2048):
        ids=available[lo:lo+2048];zeros=np.zeros(len(ids),dtype=np.int16);accept(x[ids],ids,zeros,zeros,zeros)
    originals=accepted;log(f'data: retained {originals} distinct original DB samples')
    angle_choices=np.array([-7,-5,-3,3,5,7],dtype=np.int16)
    generated=0
    while accepted<n:
        count=min(4096,n-accepted+128);ids=rng.choice(available,size=count,replace=True)
        angles=rng.choice(angle_choices,size=count);dxs=rng.integers(-1,2,size=count,dtype=np.int16);dys=rng.integers(-1,2,size=count,dtype=np.int16)
        batch=image_transform(x[ids],angles,dxs,dys);accept(batch,ids,angles,dxs,dys);generated+=count
        log(f'data: {accepted}/{n}, duplicate rejections={rejected}')
    images.flush();db.flush();qb.flush()
    prov=np.array(provenance,dtype=np.int32)
    np.savez(ROOT/'inputs/db_provenance.npz',source_train_id=prov[:,0],label=prov[:,1],angle_deg=prov[:,2],dx=prov[:,3],dy=prov[:,4])
    query_ids=[]
    for c in range(10):
        choices=rng.permutation(np.flatnonzero(data['y_test']==c));count=0
        for j in choices:
            v=normalize(data['x_test'][j:j+1],perm)[0];z=quantize(v)
            if hashlib.sha256(z.tobytes()).digest() in seen:continue
            query_ids.append(int(j));count+=1
            if count==2:break
        assert count==2
    query_ids=np.array(query_ids,dtype=np.int32)
    qimages=data['x_test'][query_ids];q=normalize(qimages,perm)
    np.save(ROOT/'inputs/q_images.npy',qimages);np.save(ROOT/'inputs/q.npy',q);np.save(ROOT/'inputs/q_quantized.npy',quantize(q))
    np.savez(ROOT/'inputs/q_provenance.npz',source_test_id=query_ids,label=data['y_test'][query_ids])
    report=dict(N=n,d=784,query_count=len(q),codebook_training_count=len(selected),
        original_db_count=originals,augmented_db_count=n-originals,generated_augmentation_attempts=generated,
        duplicate_rejections=rejected,unique_quantized_db_count=len(seen),query_db_exact_overlaps=0,
        train_db_source_overlap=int(len(np.intersect1d(selected,prov[:,0]))),
        db_class_counts=np.bincount(prov[:,1],minlength=10).tolist(),query_test_ids=query_ids.tolist(),
        source_url='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',
        source_sha256=sha_file(ROOT/'inputs/mnist_original.npz'),train_sha256=train_hash,
        seconds=time.perf_counter()-start)
    json_write(ROOT/'results/data_preparation.json',report);log('data preparation complete '+json.dumps(report))

if __name__=='__main__':main()
