#include <cstdint>
#include <cmath>
struct Item {float *w,*m,*v; const float *g; int64_t n; float step, invbc2, decay;};
static void update(const Item& a) {
 float* __restrict w=a.w; float* __restrict m=a.m; float* __restrict v=a.v;
 const float* __restrict g=a.g;
 for(int64_t i=0;i<a.n;++i){
  float x=g[i], mm=m[i]+0.1f*(x-m[i]), vv=0.999f*v[i]+0.001f*(x*x);
  w[i]=w[i]*a.decay-a.step*mm/(std::sqrt(vv)*a.invbc2+1e-8f);
  m[i]=mm;v[i]=vv;
 }
}
extern "C" void stream_adamw(const Item* items,int count){for(int j=0;j<count;++j)update(items[j]);}
