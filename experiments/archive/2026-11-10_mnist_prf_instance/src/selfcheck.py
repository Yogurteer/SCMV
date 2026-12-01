"""Checks that catch modular overflow and signed/limb arithmetic mistakes."""
from common import *

def main():
    n=Native();stream=Stream(hashlib.sha256(b'SCMV-selfcheck').digest())
    a=stream.field((9,11));b=stream.field((11,7));a[0,:]=P-1;b[:,0]=P-1
    for aa in [a.astype(np.int64),a.astype(np.int64)-P]:
        got=modmm(aa,b)
        want=np.array([[sum(int(aa[i,z])*int(b[z,j]) for z in range(11))%P for j in range(7)] for i in range(9)],dtype=np.uint32)
        assert np.array_equal(got,want)
    big=stream.field((9,1599));v=stream.field(1599);big[0]=P-1;v[:41]=P-1
    want=np.array([sum(int(z)*int(t) for z,t in zip(row,v))%P for row in big],dtype=np.uint32)
    assert np.array_equal(n.mv(big,v),want)
    idx=partition(hashlib.sha256(b'partition-check').digest());ids=np.array([0,3,8],dtype=np.int64)
    want=np.array([[sum(int(big[i,c])*int(v[c]) for c in block)%P for block in idx] for i in ids],dtype=np.uint32)
    assert np.array_equal(n.blocks(big,ids,idx,v),want)
    assert n.rank(np.eye(20,dtype=np.uint32))==20
    assert n.rank(np.ones((10,14),dtype=np.uint32))==1
    assert np.array_equal(Stream(bytes(32)).field(100),Stream(bytes(32)).field(100))
    json_write(ROOT/'results/arithmetic_selfcheck.json',{'passed':True,'checks':['signed/general modular matrix multiplication vs Python big integers','1599-element modular dot vs Python big integers','all 39 shuffled blocks vs Python big integers','full rank and deficient rank fixtures','deterministic AES stream'],'overflow_stress':'includes repeated p-1 products'})
    log('arithmetic selfcheck passed')

if __name__=='__main__':main()
