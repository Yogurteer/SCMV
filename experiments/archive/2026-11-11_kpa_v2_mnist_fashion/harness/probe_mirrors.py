import time
import urllib.request

URLS = [
    "https://cdn.jsdelivr.net/gh/zalandoresearch/fashion-mnist@master/data/fashion/train-images-idx3-ubyte.gz",
    "https://ghproxy.net/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
    "https://gh-proxy.com/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
    "https://hf-mirror.com/datasets/zalandoresearch/fashion_mnist/resolve/main/train-images-idx3-ubyte.gz",
    "https://mirror.ghproxy.com/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
]

for u in URLS:
    t0 = time.time()
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=20) as r:
            chunk = r.read(2 * 1024 * 1024)
            dt = time.time() - t0
            print(f"OK  {u}  status={r.status} first={len(chunk)}B in {dt:.1f}s  rate={len(chunk)/max(dt,1e-6)/1024:.0f}KB/s")
    except Exception as e:
        print(f"ERR {u}  {type(e).__name__}: {e}")
