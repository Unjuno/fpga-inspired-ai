#include "../stage353/reuse.cpp"

// IDs and output are time-major. A call owns a KV slot until all results retire.
extern "C" int rollout32(const Config* c,int n,int tile,int mode,const int* tokens,
                         float* kv,float* y,int* wins) {
    if(n!=1 && n!=2 && n!=4 && n!=8) return -1;
    if(mode<0 || mode>2) return -1;
    uint8_t bans[8*2048]={};
    for(int t=0;t<32;++t) {
        if(mode==2 && t>=3) {
            std::fill_n(bans,n*2048,0);
            for(int j=0;j<n;++j)
                for(int i=0;i+2<t;++i)
                    if(wins[i*n+j]==wins[(t-2)*n+j] && wins[(i+1)*n+j]==wins[(t-1)*n+j])
                        bans[j*2048+wins[(i+2)*n+j]]=1;
        }
        const int* ids=(!t || mode==0) ? tokens+(63+t)*n : wins+(t-1)*n;
        int status=batch(c,n,tile,ids,63+t,kv,y,bans,wins+t*n);
        if(status) return status;
    }
    return 0;
}
