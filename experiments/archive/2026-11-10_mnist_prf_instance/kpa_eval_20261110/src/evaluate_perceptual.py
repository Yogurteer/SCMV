"""LPIPS-Alex and CLIP ViT-B/32 on 128 fixed reconstruction pairs/cell."""
import hashlib
import json
import os
import re
import time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
import torch
import torch.nn.functional as F
import lpips
import clip
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)

def prep(x, size):
    return F.interpolate(x[:,None].repeat(1,3,1,1), size=(size,size), mode="bicubic", align_corners=False).clamp(0,1)

def main():
    start=time.time()
    device="cpu"
    ln=lpips.LPIPS(net="alex",version="0.1").to(device).eval()
    cm,_=clip.load("ViT-B/32",device=device,download_root=str(OUT/"model_cache/clip"))
    cm.eval()
    mean=torch.tensor([0.48145466,0.4578275,0.40821073])[None,:,None,None]
    std=torch.tensor([0.26862954,0.26130258,0.27577711])[None,:,None,None]
    target=np.load(OUT/"recon/targets.npz")["images"].reshape(-1,28,28)
    n=len(target); print("target_sample",n,flush=True)
    target=torch.from_numpy(target.astype(np.float32)/255)
    def features(x):
        with torch.no_grad():
            z=cm.encode_image((prep(x,224)-mean)/std).float()
            return F.normalize(z,dim=1)
    tf=[]
    with torch.no_grad():
        for i in range(0,n,16):tf.append(features(target[i:i+16]))
        tf=torch.cat(tf)
        ident=ln(prep(target[:4],64)*2-1,prep(target[:4],64)*2-1).flatten().abs().max().item()
        assert ident < 1e-6
        assert (tf*tf).sum(1).sub(1).abs().max().item()<1e-5
        paths=sorted((OUT/"recon").glob("*.npz"))
        paths=[p for p in paths if p.name!="targets.npz"]
        cache={}
        with (OUT/"results/perceptual_metrics.jsonl").open("w",encoding="utf8") as out:
            for path in paths:
                img=np.load(path)["images"].reshape(-1,28,28)
                assert len(img)==n
                digest=hashlib.sha256(img.tobytes()).hexdigest()
                if digest not in cache:
                    x=torch.from_numpy(img.astype(np.float32)/255)
                    lv=[];cv=[]
                    for i in range(0,n,16):
                        rx=x[i:i+16];tx=target[i:i+16]
                        lv.append(ln(prep(rx,64)*2-1,prep(tx,64)*2-1).flatten())
                        cv.append((features(rx)*tf[i:i+16]).sum(dim=1))
                    cache[digest]=(float(torch.cat(lv).mean()),float(torch.cat(cv).mean()))
                l,c=cache[digest]
                rec={"file":path.stem,"n":n,"lpips_alex":l,"clip_vit_b32_cosine":c,
                     "input":"grayscale 28x28, repeated RGB, resized 64 for LPIPS / 224 for CLIP",
                     "model_domain_warning":"Both pretrained models target natural images, not MNIST digits."}
                out.write(json.dumps(rec)+"\n");out.flush()
                print(json.dumps({"file":path.stem,"lpips":round(l,4),"clip":round(c,4),"elapsed_s":round(time.time()-start,1)}),flush=True)
    (OUT/"results/perceptual_config.json").write_text(json.dumps({"n":n,"device":"cpu","lpips":"LPIPS 0.1 AlexNet ImageNet pretrained",
      "clip":"OpenAI CLIP ViT-B/32 pretrained","lpips_identical_pair_max_abs":ident,"seconds":time.time()-start},indent=2),encoding="utf8")
if __name__=="__main__":main()
