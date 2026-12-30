// Fixed Transformer A single-token data path. External prefill supplies the KV prefix.
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
template<int N,int M,int B>
void project(const float* x,const float*& p,float* y) {
    if constexpr (B==1) {
        for(int i=0;i<M;++i) {
            float sum=0;
            for(int j=0;j<N;++j) sum+=x[j]*p[i*N+j];
            y[i]=sum;
        }
    } else {
        static_assert(M%B==0);
        for(int i=0;i<M;i+=B) {
            alignas(64) float acc[B]={};
            for(int j=0;j<N;++j)
                for(int k=0;k<B;++k) acc[k]+=x[j]*p[i*N+j*B+k];
            std::copy_n(acc,B,y+i);
        }
    }
    p+=N*M;
}

void norm(const float* x,const float*& p,float* y) {
    float ss=0;
    for(int i=0;i<96;++i) ss+=x[i]*x[i];
    float scale=1.f/std::sqrt(ss/96+1e-5f);
    for(int i=0;i<96;++i) y[i]=x[i]*scale*p[i];
    p+=96;
}

template<class Address>
inline void attention_at(float* qkv,const float* rope,int t,Address at,float* a) {
    for(int i=0;i<144;i+=2) {
        float re=qkv[i],im=qkv[i+1],c=rope[i%24],s=rope[i%24+1];
        qkv[i]=re*c-im*s;
        qkv[i+1]=re*s+im*c;
    }
    for(int g=0;g<2;++g) {
        std::copy_n(qkv+96+24*g,24,at(g,t));
        std::copy_n(qkv+144+24*g,24,at(g+2,t));
        for(int h=2*g;h<2*g+2;++h) {
            float score[96],peak=-INFINITY,total=0;
            for(int j=0;j<=t;++j) {
                float sum=0;
                for(int i=0;i<24;++i) sum+=qkv[h*24+i]*at(g,j)[i];
                score[j]=sum/std::sqrt(24.f);
                peak=std::max(peak,score[j]);
            }
            for(int j=0;j<=t;++j) total+=(score[j]=std::exp(score[j]-peak));
            float* out=a+24*h;
            std::fill_n(out,24,0.f);
            for(int j=0;j<=t;++j) {
                float w=score[j]/total;
                for(int i=0;i<24;++i) out[i]+=w*at(g+2,j)[i];
            }
        }
    }
}

inline void attention(float* qkv,const float* rope,int t,float* kv,float* a) {
    attention_at(qkv,rope,t,[=](int plane,int j){return kv+(plane*96+j)*24;},a);
}

template<int B>
void step(const float* p,const float* token,const float* rope,int t,float* kv,float* y) {
    alignas(64) float x[96],z[96],qkv[192],a[96],d[96],ff[384];
    std::copy_n(token,96,x);
    for(int layer=0;layer<3;++layer) {
        norm(x,p,z);
        project<96,192,B>(z,p,qkv);
        attention(qkv,rope,t,kv,a);
        kv+=4*96*24;
        project<96,96,B>(a,p,d);
        for(int i=0;i<96;++i) x[i]+=d[i];
        norm(x,p,z);
        project<96,384,B>(z,p,ff);
        for(int i=0;i<192;++i) ff[i]=ff[i]/(1.f+std::exp(-ff[i]))*ff[192+i];
        project<192,96,B>(ff,p,d);
        for(int i=0;i<96;++i) x[i]+=d[i];
    }
    norm(x,p,y);
}
}

extern "C" int advance(int width,const float* weights,const float* embedding,int id,
                       const float* cis,int pos,float* kv,float* y) {
    if(pos<0 || pos>=96 || id<0 || id>=2048) return -1;
    switch(width) {
#define RUN(B) case B: step<B>(weights,embedding+id*96,cis+pos*24,pos,kv,y); return 0
        RUN(1); RUN(8); RUN(16); RUN(32); RUN(96);
#undef RUN
        default: return -1;
    }
}
