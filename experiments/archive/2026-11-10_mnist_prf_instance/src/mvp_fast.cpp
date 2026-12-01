// Same PRF/PRG, field, random partition distribution, index ciphertext and ranking.
// Optimizations change scheduling and implementation only.
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
static constexpr uint64_t P=2147483647ULL;
static inline uint32_t red(uint64_t z){z=(z&P)+(z>>31);z=(z&P)+(z>>31);return uint32_t(z>=P?z-P:z);}
static int threads=4;
static inline void le64(unsigned char* p,uint64_t x){for(int j=0;j<8;j++)p[j]=uint8_t(x>>(8*j));}
static uint64_t get64(const unsigned char*p){uint64_t v=0;for(int j=0;j<8;j++)v|=uint64_t(p[j])<<(8*j);return v;}

static void row_fields(const unsigned char* rootkey,uint64_t row,uint32_t* out,int n){
 unsigned char msg[16],key[32],iv[16]={0};unsigned int kl=32;le64(msg,1);le64(msg+8,row);
 HMAC(EVP_sha256(),rootkey,32,msg,16,key,&kl);
 EVP_CIPHER_CTX*ctx=EVP_CIPHER_CTX_new();EVP_EncryptInit_ex(ctx,EVP_aes_256_ctr(),nullptr,key,iv);
 std::vector<unsigned char> zero(n*4,0),raw(n*4);int filled=0,nb;
 while(filled<n){int need=(n-filled)*4;EVP_EncryptUpdate(ctx,raw.data(),&nb,zero.data(),need);
  for(int j=0;j<need;j+=4){uint32_t x;memcpy(&x,raw.data()+j,4);x&=uint32_t(P);if(x<P)out[filled++]=x;}}
 EVP_CIPHER_CTX_free(ctx);
}
static void shake(const char* domain,const unsigned char*tok,unsigned char*out,size_t n){
 EVP_MD_CTX*ctx=EVP_MD_CTX_new();EVP_DigestInit_ex(ctx,EVP_shake256(),nullptr);
 EVP_DigestUpdate(ctx,domain,strlen(domain)+1);EVP_DigestUpdate(ctx,tok,32);EVP_DigestFinalXOF(ctx,out,n);EVP_MD_CTX_free(ctx);
}
struct Index{
 std::unordered_map<std::string,std::array<unsigned char,16>>tab;
 std::vector<unsigned char>buf;
};
extern "C" {
void fast_threads(int n){threads=n;omp_set_num_threads(n);}
void fast_partition(const unsigned char*seed,int64_t*out,int n){
 // Exactly the byte stream and rejection-sampled Fisher-Yates of common.Stream.
 int count=n-1;std::vector<unsigned char>zero(count*8,0),raw(count*8);unsigned char iv[16]={0};int nb;
 EVP_CIPHER_CTX*ctx=EVP_CIPHER_CTX_new();EVP_EncryptInit_ex(ctx,EVP_aes_256_ctr(),nullptr,seed,iv);
 EVP_EncryptUpdate(ctx,raw.data(),&nb,zero.data(),int(raw.size()));
 for(int i=0;i<n;i++)out[i]=i;int pos=0;
 for(int i=n-1;i>0;i--){uint64_t x;uint64_t m=i+1;__uint128_t lim=((__uint128_t(1)<<64)/m)*m;
  do{if(pos<count){x=get64(raw.data()+pos*8);pos++;}else{unsigned char z[8]={0},r[8];EVP_EncryptUpdate(ctx,r,&nb,z,8);x=get64(r);}}while(__uint128_t(x)>=lim);
  std::swap(out[i],out[x%m]);}
 EVP_CIPHER_CTX_free(ctx);
}
void fast_mask_rows(const unsigned char*rootkey,const int64_t*ids,int rows,int n,uint32_t*out){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<rows;i++)row_fields(rootkey,uint64_t(ids[i]),out+uint64_t(i)*n,n);
}
void fast_mask_dot(const unsigned char*rootkey,const int64_t*ids,int rows,int n,const uint32_t*q,uint32_t*out){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<rows;i++){std::vector<uint32_t> r(n);row_fields(rootkey,uint64_t(ids[i]),r.data(),n);uint64_t z=0;
  for(int j=0;j<n;j++){uint64_t t=uint64_t(r[j])*q[j];z+=(t&P)+(t>>31);}out[i]=red(z);}
}
void fast_mv(const uint32_t*a,const uint32_t*v,uint32_t*out,int rows,int cols){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<rows;i++){uint64_t z=0;for(int j=0;j<cols;j++){uint64_t t=uint64_t(a[uint64_t(i)*cols+j])*v[j];z+=(t&P)+(t>>31);}out[i]=red(z);}
}
void fast_query(const int16_t*q,const uint32_t*c,const uint32_t*alpha,const int64_t*idx,uint32_t*qt,uint32_t*qh){
 for(int j=0;j<1599;j++){int64_t v=j<784?q[j]:(j==784?1:0);int64_t z=int64_t(c[j])+v;if(z<0)z+=P;if(z>=int64_t(P))z-=P;qt[j]=uint32_t(z);}
 for(int j=0;j<39;j++)for(int t=0;t<41;t++){int col=idx[j*41+t];qh[col]=red(uint64_t(qt[col])*alpha[j]);}
}
void fast_decode(const uint32_t*y,const uint32_t*iv,const uint32_t*rho,int64_t*out,int rows){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<rows;i++){uint64_t z=0;for(int j=0;j<39;j++){uint64_t t=uint64_t(y[i*39+j])*iv[j];z+=(t&P)+(t>>31);}
  uint32_t a=red(z);int64_t v=int64_t(a)-rho[i];if(v<0)v+=P;if(v>int64_t(P/2))v-=P;out[i]=v;}
}
void fast_center_rho(const uint32_t*head,const int16_t*q,const uint32_t*rc,uint32_t*out){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<800;i++){uint64_t z=0;for(int j=0;j<785;j++){int64_t v=j<784?q[j]:1;uint32_t vv=uint32_t(v<0?v+P:v);uint64_t t=uint64_t(head[i*785+j])*vv;z+=(t&P)+(t>>31);}out[i]=red(uint64_t(red(z))+rc[i]);}
}
void fast_blocks(const uint32_t*a,const int64_t*ids,const int64_t*idx,const uint32_t*q,uint32_t*out,int rows){
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<rows;i++)for(int j=0;j<39;j++){uint64_t z=0;for(int t=0;t<41;t++){int col=idx[j*41+t];uint64_t v=uint64_t(a[uint64_t(ids[i])*1599+col])*q[col];z+=(v&P)+(v>>31);}out[i*39+j]=red(z);}
}
void fast_probes(const int16_t*q,const int64_t*gamma,uint16_t*out){
 for(int u=0;u<8;u++){int64_t norm[2]={0,0};for(int j=0;j<2;j++)for(int t=0;t<49;t++){int64_t v=q[(2*u+j)*49+t];norm[j]+=v*v;}
  std::array<std::pair<int64_t,int>,2500>a;for(int l=0;l<50;l++)for(int r=0;r<50;r++){int c=l*50+r;a[c]={norm[0]+norm[1]-gamma[(u*2)*50+l]-gamma[(u*2+1)*50+r],c};}
  std::partial_sort(a.begin(),a.begin()+25,a.end());for(int j=0;j<25;j++)out[u*25+j]=uint16_t(a[j].second);}
}
void fast_tokens(const unsigned char*table,const uint16_t*cells,const uint16_t*order,unsigned char*out){
 for(int u=0;u<8;u++)for(int j=0;j<25;j++){int cell=cells[u*25+order[u*25+j]];memcpy(out+(u*25+j)*32,table+(u*2500+cell)*32,32);}
}
void* fast_index_create(const unsigned char*labels,const unsigned char*headers,int count,const unsigned char*buf,uint64_t size){
 Index*idx=new Index;idx->tab.reserve(count*2);idx->buf.assign(buf,buf+size);
 for(int j=0;j<count;j++){std::array<unsigned char,16>h;memcpy(h.data(),headers+j*16,16);idx->tab.emplace(std::string((const char*)labels+j*32,32),h);}return idx;
}
void fast_index_free(void*ptr){delete static_cast<Index*>(ptr);}
int fast_index_search(void*ptr,const unsigned char*tokens,int64_t*out,uint16_t*votes_out,uint64_t*postings){
 const Index*idx=static_cast<Index*>(ptr);std::vector<uint16_t>local(uint64_t(threads)*100000,0);std::vector<uint64_t>hits(threads,0);int bad=0;
 #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:bad)
 for(int j=0;j<200;j++){
  int thread=omp_get_thread_num();const unsigned char*tok=tokens+j*32;unsigned char input[46],lab[32],hp[16];
  const char*prefix="SCMV/label/v1";size_t k=strlen(prefix)+1;memcpy(input,prefix,k);memcpy(input+k,tok,32);SHA256(input,k+32,lab);
  auto it=idx->tab.find(std::string((const char*)lab,32));if(it==idx->tab.end()){bad=1;continue;}
  shake("SCMV/header/v1",tok,hp,16);for(int z=0;z<16;z++)hp[z]^=it->second[z];uint64_t pos=get64(hp),size=get64(hp+8);
  if(pos+size>idx->buf.size()||size%4){bad=1;continue;}
  std::vector<unsigned char>body(size);if(size)shake("SCMV/body/v1",tok,body.data(),size);hits[thread]+=size/4;
  for(uint64_t off=0;off<size;off+=4){uint32_t id=0;for(int z=0;z<4;z++)id|=uint32_t(body[off+z]^idx->buf[pos+off+z])<<(8*z);
   if(id>=100000){bad=1;continue;}local[uint64_t(thread)*100000+id]++;}
 }
 if(bad)return -1;
 #pragma omp parallel for num_threads(threads) schedule(static)
 for(int i=0;i<100000;i++){uint16_t v=0;for(int t=0;t<threads;t++)v+=local[uint64_t(t)*100000+i];votes_out[i]=v;}
 int count=0;for(int score=8;score>=1&&count<500;score--)for(int i=0;i<100000&&count<500;i++)if(votes_out[i]==score)out[count++]=i;
 *postings=0;for(auto h:hits)*postings+=h;return count;
}
}
