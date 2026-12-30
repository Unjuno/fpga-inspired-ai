#include "../stage370/refill.cpp"
#include "prefix.h"

// 8 to 64 requests, eight lanes. Layout zero keeps the same issue
// schedule and allocation bookkeeping but uses the dense attention path.
#ifdef COMPACT_LANES
extern "C" int gated_chunk(const Config* c,int n,int page,int budget,int layout,int stop,
                    const int* limits,float* prefix,float* pool,float* y,
                    int* out,float* trace,int* stats,int mode,int* histogram) {
    if(mode<0 || mode>3 || layout<7) return -6;
#else
extern "C" int paged_chunk(const Config* c,int n,int page,int budget,int layout,int stop,
                    const int* limits,float* prefix,float* pool,float* y,
                    int* out,float* trace,int* stats) {
#endif
    if(n<8 || n>64 || (page!=4 && page!=8 && page!=16) || budget<32 || budget>256 ||
       budget%page || layout<0 || layout>8) return -1;
    int free_list[64],frames[64][8],address[64][32],nfree=budget/page;
    for(int i=0;i<nfree;++i) free_list[i]=nfree-1-i;
    int len[64],queue[64],count=0,next=0,owned[64]={},slots[8];
    std::fill_n(slots,8,64);
    uint8_t banned[2048]={};
    for(int i=0;i<n;++i) {
        if(limits[i]<1 || limits[i]>32) return -2;
        len[i]=1;
        out[32*i]=predict(c,nullptr,nullptr,y+96*i,0,63,banned);
        if(limits[i]>1 && out[32*i]!=stop) queue[count++]=i;
    }
    // Stage 384 uses the largest declared cap, never a realized stop.
    // Keep the guarantee valid even when the next owner is longer.
    int reserve=layout==7 ? (*std::max_element(limits,limits+n)-2+page)/page : 32/page;
    // Stage 388. Every live set is a subset of at most eight requests.
    if(layout==8) {
        int pages[64],bound=0;
        for(int i=0;i<n;++i) pages[i]=(limits[i]+page-2)/page;
        std::partial_sort(pages,pages+8,pages+n,[](int a,int b){return a>b;});
        for(int i=0;i<8;++i) bound+=pages[i];
        if(bound>nfree) return -5;
        reserve=0;
    }
    int ticks=0,blocked=0,peak=0,allocs=0;
    alignas(64) float hidden[8*96],scratch[4*96*24];
    auto access=[&](int,int r,int layer,float* q,const float* rope,int t,float* a){
        if(r==64) return attention(q,rope,t,scratch,a);
        // Layouts 4–6 retain lane rotation and specialize prefix access.
        if(layout>=4) {
            auto pre=prefix+(12*r+layer*4)*64*24;
            auto tail=pool+layer*4*budget*24;
            if(layout==4) return prefix_attention<1,false>(q,rope,t,a,pre,tail,budget,address[r]);
            if(layout==5) return prefix_attention<2,false>(q,rope,t,a,pre,tail,budget,address[r]);
            return prefix_attention<2,true>(q,rope,t,a,pre,tail,budget,address[r]);
        }
        attention_at(q,rope,t,[&](int plane,int j){
            int p=layer*4+plane;
            if(j<64) return prefix+((12*r+p)*64+j)*24;
            return pool+(p*budget+address[r][j-64])*24;
        },a);
    };
    while(true) {
        int order[8],active=0,pos[8]={},ids[8]={},issued[8];
        std::fill_n(issued,8,64);
        for(int b=0;b<8;++b) {
            if(slots[b]==64 && next<count) slots[b]=queue[next++];
            if(slots[b]!=64) order[active++]=b;
        }
        if(!active) break;
        std::sort(order,order+active,[&](int a,int b){return slots[a]<slots[b];});
        int oldest=slots[order[0]];
        for(int h=0;h<active;++h) {
            int b=order[h],r=slots[b],k=len[r]-1;
            if(k%page==0) {
                if(nfree<1 || (h && nfree<=reserve-owned[oldest])) {
                    if(!h) return -3;
                    ++blocked;
                    continue;
                }
                frames[r][owned[r]++]=free_list[--nfree];
                ++allocs;
            }
            int addr=frames[r][k/page]*page+k%page,span=std::min(page,8);
            if(layout==2) addr^=(addr/8)&7;
            if(layout>=3) addr=addr-addr%span+(addr+b)%span;
            address[r][k]=addr;
            issued[b]=r;
            pos[b]=64+k;
            ids[b]=out[32*r+k];
        }
        ++ticks;
        peak=std::max(peak,budget-page*nfree);
#ifdef COMPACT_LANES
        // Keep persistent ownership and KV addresses in original lane space.
        int original[8],live=0;
        for(int b=0;b<8;++b) {
            if(issued[b]==64) continue;
            original[live]=b;
            if(mode) {
                ids[live]=ids[b];
                pos[live]=pos[b];
                issued[live]=issued[b];
            }
            ++live;
        }
        if(!live) return -7;
        if(histogram) ++histogram[live-1];
        int width=mode==0 ? 8 : mode==1 ? (live<=1 ? 1 : live<=2 ? 2 : live<=4 ? 4 : 8) : live;
        if(mode) for(int b=live;b<8;++b) {
            issued[b]=64; ids[b]=0; pos[b]=0;
        }
        int tile=mode==3 && width<=4 ? 96 : 32;
        #define ISSUE(W) case W: batch_step<W,true>(c,ids,0,nullptr,hidden,tile,pos,issued,access); break
        switch(width) {
            ISSUE(1); ISSUE(2); ISSUE(3); ISSUE(4);
            ISSUE(5); ISSUE(6); ISSUE(7); ISSUE(8);
        }
        #undef ISSUE
#else
        if(layout) batch_step<8,true>(c,ids,0,nullptr,hidden,32,pos,issued,access);
        else batch_step<8,true>(c,ids,0,prefix,hidden,32,pos,issued);
#endif
        for(int b=0;b<8;++b) {
            int r=issued[b];
            if(r==64) continue;
            if(trace) std::copy_n(hidden+96*b,96,trace+(31*r+len[r]-1)*96);
            int token=predict(c,nullptr,nullptr,hidden+96*b,0,63,banned);
            out[32*r+len[r]++]=token;
            if(token==stop || len[r]==limits[r]) {
                while(owned[r]) free_list[nfree++]=frames[r][--owned[r]];
#ifdef COMPACT_LANES
                slots[mode ? original[b] : b]=64;
#else
                slots[b]=64;
#endif
            }
        }
    }
    stats[0]=blocked; stats[1]=peak; stats[2]=allocs;
    return nfree==budget/page ? ticks : -4;
}

#ifdef COMPACT_LANES
extern "C" int paged_chunk(const Config* c,int n,int page,int budget,int layout,int stop,
                    const int* limits,float* prefix,float* pool,float* y,
                    int* out,float* trace,int* stats) {
    return gated_chunk(c,n,page,budget,layout,stop,limits,prefix,pool,y,out,trace,stats,0,nullptr);
}
#endif

extern "C" int paged(const Config* c,int page,int budget,int layout,int stop,
                    const int* limits,float* prefix,float* pool,float* y,
                    int* out,float* trace,int* stats) {
    return paged_chunk(c,64,page,budget,layout,stop,limits,prefix,pool,y,out,trace,stats);
}
