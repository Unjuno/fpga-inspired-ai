#include "../stage350/fuse.cpp"
#include <immintrin.h>

// Transposed [24,4,16] projection. A skipped input removes a complete
// vector multiply. A masked weight only removes active scalar elements.
template<int X,bool Mask>
inline void vector_head(const Config* c,const float* y,const int32_t* weights,
                        const uint16_t* masks,int32_t* x,int32_t* v) {
    float peak=1e-12f;
    for(int i=0;i<96;++i) peak=std::max(peak,std::abs(y[i]));
    float scale=peak/127.f;
    for(int i=0;i<96;++i) x[i]=int32_t(std::nearbyint(y[i]/scale));
    for(int g=0;g<24;++g) {
        __m512i sum=_mm512_setzero_si512();
        for(int i=4*g;i<4*g+4;++i) {
            if constexpr(X>=0) if(std::abs(x[i])<=X) continue;
            auto a=_mm512_set1_epi32(x[i]);
            auto b=_mm512_loadu_si512(weights+16*i);
            if constexpr(Mask)
                sum=_mm512_add_epi32(sum,_mm512_maskz_mullo_epi32(masks[i],a,b));
            else sum=_mm512_add_epi32(sum,_mm512_mullo_epi32(a,b));
        }
        auto value=_mm512_mullo_epi32(sum,_mm512_set1_epi32(c->m[g]));
        value=_mm512_srai_epi32(_mm512_add_epi32(value,_mm512_set1_epi32(256)),9);
        _mm512_storeu_si512(v+16*g,value);
    }
}

inline void project_mode(int mode,const Config* c,const float* y,const int32_t* w,
                         const uint16_t* mask,int32_t* x,int32_t* v) {
    switch(mode) {
        case 0: return project_head(c,y,x,v);
        case 1: return vector_head<-1,false>(c,y,w,mask,x,v);
        case 2: return vector_head<0,false>(c,y,w,mask,x,v);
        case 3: return vector_head<-1,true>(c,y,w,mask,x,v);
        case 4: return vector_head<0,true>(c,y,w,mask,x,v);
        case 5: return vector_head<1,false>(c,y,w,mask,x,v);
        case 6: return vector_head<4,false>(c,y,w,mask,x,v);
        case 7: return vector_head<0,true>(c,y,w,mask,x,v); // thresholded mask
    }
}

extern "C" void heads(const Config* c,int mode,int n,const float* y,const int32_t* w,
                      const uint16_t* masks,int32_t* x,int32_t* v,int* winners) {
    uint8_t banned[2048]={};
    for(int i=0;i<n;++i) {
        project_mode(mode,c,y+96*i,w,masks,x+96*i,v+384*i);
        if(winners) winners[i]=evaluate(nullptr,v+384*i,c->codes,c->bank,c->index,x+96*i,c->cuts,banned);
    }
}

extern "C" void rollout(const Config* c,int mode,float* y,float* kv,const int32_t* w,
                        const uint16_t* masks,int* winners,float* trace) {
    uint8_t banned[2048]={};
    alignas(64) int32_t x[96],v[384];
    for(int t=0;t<32;++t) {
        if(t) step<96>(c->weights,c->embedding+96*winners[t-1],c->cis+(63+t)*24,63+t,kv,y);
        if(trace) std::copy_n(y,96,trace+96*t);
        project_mode(mode,c,y,w,masks,x,v);
        winners[t]=evaluate(nullptr,v,c->codes,c->bank,c->index,x,c->cuts,banned);
    }
}
