#include <type_traits>
#include "../stage350/fuse.cpp"
#include <immintrin.h>

// Each adjacent group of L outputs occupies one or more SIMD registers per stream.
// The immutable weight layout remains the Stage 347 width-96 layout.
template<int S,int L>
void broadcast(const float* x,const float* w,float* y,int n,int m) {
    for(int r=0;r<m;r+=96) {
        for(int col=0;col<96;col+=L) {
            __m512 sums[S][L/16]={};
            for(int j=0;j<n;++j) {
                __m512 weight[L/16];
                for(int k=0;k<L/16;++k)
                    weight[k]=_mm512_loadu_ps(w+r*n+96*j+col+16*k);
                for(int b=0;b<S;++b) {
                    const __m512 a=_mm512_set1_ps(x[b*n+j]);
                    for(int k=0;k<L/16;++k)
                        sums[b][k]=_mm512_add_ps(sums[b][k],_mm512_mul_ps(weight[k],a));
                }
            }
            for(int b=0;b<S;++b)
                for(int k=0;k<L/16;++k)
                    _mm512_storeu_ps(y+b*m+r+col+16*k,sums[b][k]);
        }
    }
}

template<int S>
void linear(const float* x,const float*& p,float* y,int n,int m,int tile) {
#ifdef SEPARATE_CONTROL
    if(tile<=-16) {
        for(int b=0;b<S;++b) {
            if(tile==-16) broadcast<1,16>(x+b*n,p,y+b*m,n,m);
            else if(tile==-32) broadcast<1,32>(x+b*n,p,y+b*m,n,m);
            else if(tile==-48) broadcast<1,48>(x+b*n,p,y+b*m,n,m);
            else broadcast<1,96>(x+b*n,p,y+b*m,n,m);
        }
    } else
#endif
    if(tile==0) {
        for(int b=0;b<S;++b) {
            const float* q=p;
            if(n==192) project<192,96,96>(x+b*n,q,y+b*m);
            else if(m==96) project<96,96,96>(x+b*n,q,y+b*m);
            else if(m==192) project<96,192,96>(x+b*n,q,y+b*m);
            else project<96,384,96>(x+b*n,q,y+b*m);
        }
    } else if(tile==16) broadcast<S,16>(x,p,y,n,m);
    else if(tile==32) broadcast<S,32>(x,p,y,n,m);
    else if(tile==48) broadcast<S,48>(x,p,y,n,m);
    else broadcast<S,96>(x,p,y,n,m);
    p+=n*m;
}

template<int S,bool ragged=false,class Access=decltype(nullptr)>
void batch_step(const Config* c,const int* ids,int pos,float* kv,float* y,int tile,
                const int* positions=nullptr,const int* slots=nullptr,Access access=nullptr) {
    const float* p=c->weights;
    alignas(64) float x[S][96],z[S*96],qkv[S*192],a[S*96],d[S*96],ff[S*384],mid[S*192];
    for(int b=0;b<S;++b) std::copy_n(c->embedding+96*ids[b],96,x[b]);
    auto normalize=[&](float* out){
        for(int b=0;b<S;++b) {
            const float* q=p;
            norm(x[b],q,out+96*b);
        }
        p+=96;
    };
    for(int layer=0;layer<3;++layer) {
        normalize(z);
        linear<S>(z,p,qkv,96,192,tile);
        for(int b=0;b<S;++b) {
            int offset=ragged ? positions[b] : pos;
            int slot=ragged ? slots[b] : b;
            if constexpr (!std::is_same_v<Access,decltype(nullptr)>)
                access(b,slot,layer,qkv+b*192,c->cis+offset*24,offset,a+b*96);
            else attention(qkv+b*192,c->cis+offset*24,offset,kv+(slot*3+layer)*4*96*24,a+b*96);
        }
        linear<S>(a,p,d,96,96,tile);
        for(int b=0;b<S;++b) for(int i=0;i<96;++i) x[b][i]+=d[b*96+i];
        normalize(z);
        linear<S>(z,p,ff,96,384,tile);
        for(int b=0;b<S;++b)
            for(int i=0;i<192;++i)
                mid[b*192+i]=ff[b*384+i]/(1.f+std::exp(-ff[b*384+i]))*ff[b*384+192+i];
        linear<S>(mid,p,d,192,96,tile);
        for(int b=0;b<S;++b) for(int i=0;i<96;++i) x[b][i]+=d[b*96+i];
    }
    normalize(y);
}

extern "C" int batch(const Config* c,int streams,int tile,const int* ids,int pos,
                     float* kv,float* y,const uint8_t* bans,int* wins) {
    if(pos<63 || pos>=96 || (streams!=1 && streams!=2 && streams!=4 && streams!=8)) return -1;
    if(tile!=-1 && tile!=0 && tile!=16 && tile!=32 && tile!=48 && tile!=96
#ifdef SEPARATE_CONTROL
       && tile!=-16 && tile!=-32 && tile!=-48 && tile!=-96
#endif
       ) return -1;
    for(int b=0;b<streams;++b) if(ids[b]<0 || ids[b]>=2048) return -1;
    if(pos>63) {
        if(tile==-1) {
            for(int b=0;b<streams;++b)
                step<96>(c->weights,c->embedding+96*ids[b],c->cis+24*pos,pos,kv+b*3*4*96*24,y+96*b);
        } else {
            switch(streams) {
#define BATCH(S) case S: batch_step<S>(c,ids,pos,kv,y,tile); break
                BATCH(1); BATCH(2); BATCH(4); BATCH(8);
#undef BATCH
            }
        }
    }
    for(int b=0;b<streams;++b)
        wins[b]=predict(c,nullptr,kv,y+96*b,0,63,bans+2048*b);
    return 0;
}
