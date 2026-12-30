#include "../stage439/sparse.cpp"

static int guard(const Config* c,int mode,const float* y,const int32_t* w,
                 const int32_t* limits,int& hits) {
    alignas(64) int32_t x[96],v[384];
    uint8_t banned[2048]={};
    if(mode==0) {
        project_head(c,y,x,v);
        return evaluate(nullptr,v,c->codes,c->bank,c->index,x,c->cuts,banned);
    }
    int threshold=mode<=2 ? 1 : 4;
    if(threshold==1) vector_head<1,false>(c,y,w,nullptr,x,v);
    else vector_head<4,false>(c,y,w,nullptr,x,v);
    int upper=0,lower=0,affected[24],n=0;
    for(int g=0;g<24;++g) {
        int lo=0,hi=0;
        bool changed=false;
        for(int j=4*g;j<4*g+4;++j) {
            if(x[j]==0 || std::abs(x[j])>threshold) continue;
            changed=true;
            int a=x[j]*limits[2*j],b=x[j]*limits[2*j+1];
            lo+=std::min(a,b);
            hi+=std::max(a,b);
        }
        if(changed) {
            affected[n++]=g;
            upper+=(hi*c->m[g]+511)>>9;
            lower+=(lo*c->m[g])>>9;
        }
    }
    if(!n) {
        ++hits;
        return evaluate(nullptr,v,c->codes,c->bank,c->index,x,c->cuts,banned);
    }
    int prefix[128];
    for(int p=0;p<128;++p) {
        int sum=0;
        for(int g=0;g<21;++g) sum+=v[16*g+c->codes[21*p+g]];
        prefix[p]=sum;
    }
    int64_t best=INT64_MIN,second=INT64_MIN;
    int winner=0;
    for(int id=0;id<2048;++id) {
        int s=prefix[c->bank[id]];
        for(int g=21;g<24;++g) s+=v[16*g+c->index[24*id+g]];
        int64_t key=int64_t(s)*2048-id;
        if(key>best) {
            second=best; best=key; winner=id;
        } else second=std::max(second,key);
    }
    if(mode%2==0) {
        lower=0;
        for(int j=0;j<n;++j) {
            int g=affected[j],k=16*g+c->index[24*winner+g];
            int acc=0;
            for(int i=0;i<4;++i) acc+=x[4*g+i]*c->q[k*4+i];
            lower+=((acc*c->m[g]+256)>>9)-v[k];
        }
    }
    if(best-second>int64_t(upper-lower)*2048) {
        ++hits;
        return winner;
    }
    project_head(c,y,x,v);
    return evaluate(nullptr,v,c->codes,c->bank,c->index,x,c->cuts,banned);
}

extern "C" int guarded(const Config* c,int mode,int n,const float* y,const int32_t* w,
                        const int32_t* limits,int* ids) {
    int hits=0;
    for(int i=0;i<n;++i) ids[i]=guard(c,mode,y+96*i,w,limits,hits);
    return hits;
}
