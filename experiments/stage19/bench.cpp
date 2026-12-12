#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using std::vector;
struct Cache {
 int d,t,bg,bits; vector<float> fp,scale; vector<uint8_t> packed;
 Cache(const vector<float>& a,int D,int T,int BG,int bits_):d(D),t(T),bg(BG),bits(bits_) {
  if(bits==32){fp=a;return;} scale.resize(bg*t);packed.resize(bg*t*d/2);
  for(int r=0;r<bg*t;++r){float m=0;for(int j=0;j<d;++j)m=std::max(m,std::abs(a[r*d+j]));float s=m>0?m/7:1;scale[r]=s;
   for(int j=0;j<d;j+=2){int x=std::clamp((int)std::round(a[r*d+j]/s),-7,7)+8,y=std::clamp((int)std::round(a[r*d+j+1]/s),-7,7)+8;packed[(r*d+j)/2]=(uint8_t)(x|(y<<4));}
  }
 }
 float at(int r,int j) const {if(bits==32)return fp[r*d+j];uint8_t x=packed[(r*d+j)/2];return (float)((j%2?x>>4:x&15)-8)*scale[r];}
 template<int N> __m256 load(int r,int j) const {
  if constexpr(N==32)return _mm256_loadu_ps(fp.data()+r*d+j);
  uint32_t bytes;std::memcpy(&bytes,packed.data()+(r*d+j)/2,4);
  auto x=_mm_cvtsi32_si128(bytes),lo=_mm_and_si128(x,_mm_set1_epi8(15)),hi=_mm_and_si128(_mm_srli_epi16(x,4),_mm_set1_epi8(15));
  auto y=_mm_sub_epi8(_mm_unpacklo_epi8(lo,hi),_mm_set1_epi8(8));return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(y));
 }
};
static float sum8(__m256 x){auto s=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s);}
template<int N> void score(const Cache& k,const float* q,int row,float& a,float& b){int d=k.d;auto x0=_mm256_setzero_ps(),x1=x0;
 for(int j=0;j<d;j+=8){auto x=k.load<N>(row,j);x0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),x,x0);x1=_mm256_fmadd_ps(_mm256_loadu_ps(q+d+j),x,x1);}
 float s=1/std::sqrt((float)d);if constexpr(N==4)s*=k.scale[row];a=sum8(x0)*s;b=sum8(x1)*s;
}
template<int N> void add(const Cache& v,float* o,int row,float a,float b){int d=v.d;if constexpr(N==4){a*=v.scale[row];b*=v.scale[row];}auto a0=_mm256_set1_ps(a),a1=_mm256_set1_ps(b);
 for(int j=0;j<d;j+=8){auto x=v.load<N>(row,j);_mm256_storeu_ps(o+j,_mm256_fmadd_ps(a0,x,_mm256_loadu_ps(o+j)));_mm256_storeu_ps(o+d+j,_mm256_fmadd_ps(a1,x,_mm256_loadu_ps(o+d+j)));}
}
// tile=0: full two-pass. Otherwise tile-local scores + persistent online softmax state.
template<int N> void run(const Cache& k,const Cache& v,const vector<float>& q,vector<float>& out,int tile,vector<float>& scratch){int d=k.d,t=k.t,n=tile?std::min(tile,t):t;float* l0=scratch.data();float* l1=l0+n;
 for(int g=0;g<k.bg;++g){float* o=out.data()+g*2*d;const float* qq=q.data()+g*2*d;std::fill(o,o+2*d,0.f);float m0=-INFINITY,m1=-INFINITY,z0=0,z1=0;
  for(int st=0;st<t;st+=n){int len=std::min(n,t-st);float b0=m0,b1=m1;
   for(int i=0;i<len;++i){score<N>(k,qq,g*t+st+i,l0[i],l1[i]);b0=std::max(b0,l0[i]);b1=std::max(b1,l1[i]);}
   if(st){float a=std::exp(m0-b0),b=std::exp(m1-b1);z0*=a;z1*=b;for(int j=0;j<d;++j){o[j]*=a;o[d+j]*=b;}}
   m0=b0;m1=b1;
   for(int i=0;i<len;++i){float a=std::exp(l0[i]-m0),b=std::exp(l1[i]-m1);z0+=a;z1+=b;add<N>(v,o,g*t+st+i,a,b);}
  }
  for(int j=0;j<d;++j){o[j]/=z0;o[d+j]/=z1;}
 }
}
vector<double> ref(const Cache& k,const Cache& v,const vector<float>& q){int d=k.d,t=k.t;vector<double> out(k.bg*2*d),l(t);
 for(int g=0;g<k.bg;++g)for(int h=0;h<2;++h){int o=(2*g+h)*d;double m=-INFINITY,z=0;
  for(int i=0;i<t;++i){double s=0;for(int j=0;j<d;++j)s+=(double)q[o+j]*k.at(g*t+i,j);l[i]=s/std::sqrt((double)d);m=std::max(m,l[i]);}
  for(int i=0;i<t;++i){double a=std::exp(l[i]-m);z+=a;for(int j=0;j<d;++j)out[o+j]+=a*v.at(g*t+i,j);}for(int j=0;j<d;++j)out[o+j]/=z;
 }return out;
}
double err(const vector<float>& a,const vector<double>& b){double e=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i]))throw std::runtime_error("nonfinite");e=std::max(e,std::abs(a[i]-b[i]));}return e;}
struct Arm {int bits,tile;vector<float> scratch,out;};
int main(){FILE* f=std::fopen("timing.csv","w"),*a=std::fopen("audit.csv","w");if(!f||!a)return 2;
 std::fprintf(f,"seed,d,t,bits,tile,rep,ns,score_workspace_bytes\n");std::fprintf(a,"seed,d,t,bits,tile,stress,max_abs_error,quant_ref_max_abs_vs_fp32\n");
 constexpr int bg=8;for(int seed=1901;seed<=1903;++seed){std::mt19937 rng(seed);std::normal_distribution<float> normal(0,1);
  for(int d:{24,128})for(int t:{64,1024,4096}){vector<float> q(bg*2*d),k(bg*t*d),v(k.size());for(auto* x:{&q,&k,&v})for(auto& z:*x)z=normal(rng);
   Cache k32(k,d,t,bg,32),v32(v,d,t,bg,32),k4(k,d,t,bg,4),v4(v,d,t,bg,4);vector<Arm> arms;
   for(int b:{32,4})for(int tile:{0,16,64,256})arms.push_back({b,tile,vector<float>(2*(tile?std::min(tile,t):t)),vector<float>(q.size())});
   auto invoke=[&](Arm& x,const vector<float>& qq){if(x.bits==32)run<32>(k32,v32,qq,x.out,x.tile,x.scratch);else run<4>(k4,v4,qq,x.out,x.tile,x.scratch);};
   for(int stress:{1,15}){auto qq=q;for(float& x:qq)x*=stress;auto r32=ref(k32,v32,qq),r4=ref(k4,v4,qq);double qe=0;for(size_t i=0;i<r32.size();++i)qe=std::max(qe,std::abs(r32[i]-r4[i]));
    for(auto& x:arms){invoke(x,qq);double e=err(x.out,x.bits==32?r32:r4);std::fprintf(a,"%d,%d,%d,%d,%d,%d,%.10g,%.10g\n",seed,d,t,x.bits,x.tile,stress,e,x.bits==32?0:qe);if(e>=1e-4)throw std::runtime_error("audit error");}}
   for(int i=0;i<3;++i)for(auto& x:arms)invoke(x,q);vector<int> order={0,1,2,3,4,5,6,7};
   for(int rep=0;rep<20;++rep){std::shuffle(order.begin(),order.end(),rng);for(int i:order){auto& x=arms[i];auto st=std::chrono::steady_clock::now();invoke(x,q);auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-st).count();std::fprintf(f,"%d,%d,%d,%d,%d,%d,%lld,%zu\n",seed,d,t,x.bits,x.tile,rep,(long long)ns,x.scratch.size()*sizeof(float));}}
   std::fflush(f);std::fflush(a);std::printf("done %d %d %d\n",seed,d,t);std::fflush(stdout);
  }
 }std::fclose(f);std::fclose(a);
}
