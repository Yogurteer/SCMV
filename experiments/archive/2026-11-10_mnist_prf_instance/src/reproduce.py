"""Create one fresh, independent instance without overwriting existing results."""
import argparse, os, shutil, subprocess, sys, urllib.request
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description='Reproduce SCMV-PRF v1.1 with fresh private keys in a NEW sibling cx directory')
    ap.add_argument('--target',required=True,help='New absolute /home/zzp/code/cx... directory; must not already exist')
    args=ap.parse_args();source=Path(__file__).resolve().parents[1];target=Path(args.target).resolve()
    if target.parent!=source.parent or not target.name.startswith('cx') or target.exists():
        ap.error('target must be a new cx-prefixed sibling directory')
    target.mkdir(mode=0o700)
    for name in ['src','inputs','public','server','client','audit','logs','results']:(target/name).mkdir(mode=0o700)
    for p in (source/'src').iterdir():
        if p.suffix in {'.py','.cpp'}:shutil.copy2(p,target/'src'/p.name)
    cached=source/'inputs/mnist_original.npz';dest=target/'inputs/mnist_original.npz'
    if cached.exists():shutil.copy2(cached,dest)
    else:urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',dest)
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp',str(target/'src/native.cpp'),'-o',str(target/'src/native.so')],check=True)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONHASHSEED='0')
    for stage in ['selfcheck','prepare','build','run','verify']:
        with open(target/'logs'/f'{stage}.log','wb') as f:
            subprocess.run([sys.executable,'-u',str(target/'src'/f'{stage}.py')],cwd=target,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print(stage+' complete',flush=True)
    print(str(target/'results/verification_report.json'))

if __name__=='__main__':main()
