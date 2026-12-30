#include "../stage353/reuse.cpp"
#include <vector>
#include <numeric>

// All requests have a 64-token prefix. The final KV bank is scratch for padding.
template<int S>
int serve(const Config* c,int count,int policy,int stop,const int* limits,
          float* kv,float* y,int* output,int* lengths,int* completion) {
    uint8_t banned[2048]={};
    std::vector<int> order;
    for(int i=0;i<count;++i) {
        if(limits[i]<1 || limits[i]>32) return -1;
        output[32*i]=predict(c,nullptr,kv,y+96*i,0,63,banned);
        lengths[i]=1;
        completion[i]=0;
        if(limits[i]>1 && output[32*i]!=stop) order.push_back(i);
    }
    if(policy==2 || policy==3)
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return limits[a]>limits[b];});
    const bool refill=policy==1 || policy==3;
    int ticks=0,active=0;
    size_t next=0;
    int slots[S],ids[S],pos[S];
    std::fill_n(slots,S,count);
    alignas(64) float hidden[S*96];
    while(active || next<order.size()) {
        if(!active || refill) {
            for(int b=0;b<S && next<order.size();++b)
                if(slots[b]==count) {slots[b]=order[next++]; ++active;}
        }
        for(int b=0;b<S;++b) {
            int r=slots[b];
            pos[b]=r==count ? 0 : 63+lengths[r];
            ids[b]=r==count ? 0 : output[32*r+lengths[r]-1];
        }
        batch_step<S,true>(c,ids,0,kv,hidden,S==4 ? 96 : 32,pos,slots);
        ++ticks;
        for(int b=0;b<S;++b) {
            int r=slots[b];
            if(r==count) continue;
            int token=predict(c,nullptr,kv,hidden+96*b,0,63,banned);
            output[32*r+lengths[r]++]=token;
            if(lengths[r]==limits[r] || token==stop) {
                completion[r]=ticks;
                slots[b]=count;
                --active;
            }
        }
    }
    return ticks;
}

extern "C" int serve_batch(const Config* c,int n,int streams,int policy,int stop,const int* limits,
                           float* kv,float* y,int* out,int* lengths,int* completion) {
    if(n<1 || n>1024 || policy<0 || policy>3) return -1;
    if(streams==4) return serve<4>(c,n,policy,stop,limits,kv,y,out,lengths,completion);
    if(streams==8) return serve<8>(c,n,policy,stop,limits,kv,y,out,lengths,completion);
    return -1;
}
