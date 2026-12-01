#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>
static constexpr uint64_t P=2147483647ULL;
static inline uint32_t red(uint64_t z){z=(z&P)+(z>>31);z=(z&P)+(z>>31);return uint32_t(z>=P?z-P:z);}
static uint32_t power(uint32_t a,uint64_t e){uint32_t r=1;for(;e;e>>=1,a=red(uint64_t(a)*a))if(e&1)r=red(uint64_t(r)*a);return r;}
extern "C" {
void set_threads(int n){omp_set_num_threads(n);}
void mv(const uint32_t* a,const uint32_t* v,uint32_t* o,int rows,int cols){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<rows;i++){uint64_t z=0;for(int j=0;j<cols;j++){uint64_t t=uint64_t(a[uint64_t(i)*cols+j])*v[j];z+=(t&P)+(t>>31);}o[i]=red(z);}
}
void blocks(const uint32_t* a,const int64_t* ids,const int64_t* idx,const uint32_t* q,uint32_t* o,int rows,int n,int s,int b){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<rows;i++)for(int j=0;j<s;j++){uint64_t z=0;for(int t=0;t<b;t++){int c=idx[j*b+t];uint64_t x=uint64_t(a[uint64_t(ids[i])*n+c])*q[c];z+=(x&P)+(x>>31);}o[i*s+j]=red(z);}
}
int rank_mod(const uint32_t* input,int rows,int cols){
 std::vector<uint32_t>a(input,input+uint64_t(rows)*cols);int r=0;
 for(int c=0;c<cols&&r<rows;c++){
  int pick=r;while(pick<rows&&a[uint64_t(pick)*cols+c]==0)pick++;if(pick==rows)continue;
  for(int j=c;j<cols;j++)std::swap(a[uint64_t(r)*cols+j],a[uint64_t(pick)*cols+j]);
  uint32_t iv=power(a[uint64_t(r)*cols+c],P-2);
  for(int j=c;j<cols;j++)a[uint64_t(r)*cols+j]=red(uint64_t(a[uint64_t(r)*cols+j])*iv);
  #pragma omp parallel for schedule(static)
  for(int i=r+1;i<rows;i++){uint32_t f=a[uint64_t(i)*cols+c];if(!f)continue;for(int j=c;j<cols;j++){uint64_t z=uint64_t(a[uint64_t(i)*cols+j])+P-red(uint64_t(f)*a[uint64_t(r)*cols+j]);a[uint64_t(i)*cols+j]=uint32_t(z>=P?z-P:z);}}
  r++;
 }return r;
}
}
