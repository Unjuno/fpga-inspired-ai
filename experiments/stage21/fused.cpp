#include <cstddef>
// Row-major packed [gate | up], contiguous sigmoid and activation.
// CPU FP32, separate outputs; no mutation of saved inputs.
extern "C" void activation(const float* p,const float* s,float* a,int n,int m){
 for(int i=0;i<n;++i){
  const float* g=p+(size_t)i*2*m;const float* u=g+m;
  const float* t=s+(size_t)i*m;float* y=a+(size_t)i*m;
  #pragma GCC ivdep
  for(int j=0;j<m;++j)y[j]=(g[j]*t[j])*u[j];
 }
}
extern "C" void derivative(const float* p,const float* s,const float* a,const float* da,float* dp,int n,int m){
 for(int i=0;i<n;++i){
  const float* g=p+(size_t)i*2*m;const float* u=g+m;
  const float* t=s+(size_t)i*m;const float* y=a+(size_t)i*m;const float* dy=da+(size_t)i*m;
  float* dg=dp+(size_t)i*2*m;float* du=dg+m;
  #pragma GCC ivdep
  for(int j=0;j<m;++j){
   dg[j]=dy[j]*(u[j]*t[j]+y[j]*(1.f-t[j]));
   du[j]=dy[j]*(g[j]*t[j]);
  }
 }
}
