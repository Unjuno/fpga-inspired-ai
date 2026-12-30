// Include the existing implementations so the compiler can inline across stages.
#include "../stage347/step.cpp"
#include "../stage344/head.cpp"

// Bound to a single model and packed integer head for one rollout.
struct Config {
    const float *weights,*embedding,*cis;
    const int32_t *q,*m,*cuts;
    const uint8_t *codes,*bank,*index;
};

extern "C" void project_head(const Config* c,const float* y,int32_t* x,int32_t* v) {
    float peak=1e-12f;
    for(int i=0;i<96;++i) peak=std::max(peak,std::abs(y[i]));
    float scale=peak/127.f;
    for(int i=0;i<96;++i) x[i]=int32_t(std::nearbyint(y[i]/scale));
    for(int g=0;g<24;++g)
        for(int j=16*g;j<16*g+16;++j) {
            int32_t acc=0;
            for(int k=0;k<4;++k) acc+=x[4*g+k]*c->q[j*4+k];
            v[j]=(acc*c->m[g]+256)>>9;
        }
}

extern "C" int predict(const Config* c, Cache* cache, float* kv, float* y,
                       int id, int pos, const uint8_t* banned) {
    if(pos<63 || pos>=96 || id<0 || id>=2048) return -1;
    if(pos>63) step<96>(c->weights,c->embedding+96*id,c->cis+24*pos,pos,kv,y);
    alignas(64) int32_t x[96],v[384];
    project_head(c,y,x,v);
    return evaluate(cache,v,c->codes,c->bank,c->index,x,c->cuts,banned);
}
