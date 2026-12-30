#include "../stage443/guard.cpp"

extern "C" int exact_rollout(const Config* c,int mode,float* y,float* kv,const int32_t* w,
                              const int32_t* limits,int* ids) {
    int hits=0;
    for(int t=0;t<32;++t) {
        if(t) step<96>(c->weights,c->embedding+96*ids[t-1],c->cis+(63+t)*24,63+t,kv,y);
        ids[t]=guard(c,mode,y,w,limits,hits);
    }
    return hits;
}
