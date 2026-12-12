#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <limits>
// Fixed head dim 24, two query heads per KV group. Input/output FP32,
// signed symmetric int8 or offset-binary packed int4 storage, token scales FP32.
template<int BITS> static inline __m256 load8(const void* p, size_t i) {
 if constexpr(BITS==32) return _mm256_loadu_ps((const float*)p+i);
 if constexpr(BITS==8) {auto x=_mm_loadl_epi64((const __m128i*)((const int8_t*)p+i));return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));}
 uint32_t bytes;std::memcpy(&bytes,(const uint8_t*)p+i/2,4);auto x=_mm_cvtsi32_si128(bytes);auto lo=_mm_and_si128(x,_mm_set1_epi8(15));auto hi=_mm_and_si128(_mm_srli_epi16(x,4),_mm_set1_epi8(15));auto y=_mm_sub_epi8(_mm_unpacklo_epi8(lo,hi),_mm_set1_epi8(8));return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(y));
}
static inline float sum8(__m256 x){auto s=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s);}
template<int K,int V> static void run(const float* q,const void* k,const void* v,const float* ks,const float* vs,float* out,int B,int G,int T,int cap){
 const float scale=1.0f/std::sqrt(24.0f);std::vector<float> l0(T),l1(T);
 for(int bg=0;bg<B*G;++bg){
  const float* qq=q+bg*48;__m256 q0[3],q1[3];for(int j=0;j<3;++j){q0[j]=_mm256_loadu_ps(qq+j*8);q1[j]=_mm256_loadu_ps(qq+24+j*8);}
  float max0=-std::numeric_limits<float>::infinity(),max1=max0;size_t start=(size_t)bg*cap;
  for(int t=0;t<T;++t){size_t row=start+t;auto a0=_mm256_setzero_ps(),a1=a0;
   for(int j=0;j<3;++j){auto x=load8<K>(k,row*24+j*8);a0=_mm256_fmadd_ps(q0[j],x,a0);a1=_mm256_fmadd_ps(q1[j],x,a1);}
   float s=scale;if constexpr(K!=32)s*=ks[row];float z0=sum8(a0)*s,z1=sum8(a1)*s;l0[t]=z0;l1[t]=z1;max0=std::max(max0,z0);max1=std::max(max1,z1);
  }
  __m256 o0[3],o1[3];for(int j=0;j<3;++j)o0[j]=o1[j]=_mm256_setzero_ps();float den0=0,den1=0;
  for(int t=0;t<T;++t){size_t row=start+t;float a=std::exp(l0[t]-max0),b=std::exp(l1[t]-max1);den0+=a;den1+=b;if constexpr(V!=32){a*=vs[row];b*=vs[row];}auto aa=_mm256_set1_ps(a),bb=_mm256_set1_ps(b);
   for(int j=0;j<3;++j){auto x=load8<V>(v,row*24+j*8);o0[j]=_mm256_fmadd_ps(x,aa,o0[j]);o1[j]=_mm256_fmadd_ps(x,bb,o1[j]);}
  }
  auto d0=_mm256_set1_ps(1.f/den0),d1=_mm256_set1_ps(1.f/den1);for(int j=0;j<3;++j){_mm256_storeu_ps(out+bg*48+j*8,_mm256_mul_ps(o0[j],d0));_mm256_storeu_ps(out+bg*48+24+j*8,_mm256_mul_ps(o1[j],d1));}
 }
}
extern "C" int stream_attention(const float* q,const void* k,const void* v,const float* ks,const float* vs,float* out,int B,int G,int T,int cap,int kb,int vb){
 if(B<1||G<1||T<1||T>cap)return -1;
 #define CALL(K,V) if(kb==K&&vb==V){run<K,V>(q,k,v,ks,vs,out,B,G,T,cap);return 0;}
 CALL(32,32) CALL(8,8) CALL(4,4) CALL(8,4) CALL(4,8) CALL(32,8) CALL(32,4) CALL(8,32) CALL(4,32)
 return -2;
}
