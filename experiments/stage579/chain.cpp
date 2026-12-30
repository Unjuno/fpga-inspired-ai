#include <cstdint>
#include <algorithm>

// 0 replays exact interpolation, 1 accumulates scaled increments,
// 2 fuses the mixture into those increments for winner-only calls.
extern "C" void chain(int n,int mode,const int64_t* rows,const double* prior,
        const uint16_t* parent,const int32_t* offset,const uint16_t* word,
        const uint16_t* count,const uint32_t* denom,double* out,
        const int64_t* weight,const double* neural,int64_t* result) {
    constexpr int V=2048;
    double scratch[V];
    for(int b=0;b<n;b++) {
        int node[4],depth=0;
        double gain[4],s=1;
        for(int r=rows[b];r;r=parent[r]) {
            node[depth]=r;
            gain[depth++]=s/denom[r];
            s*=double(offset[r+1]-offset[r])/denom[r];
        }
        double* p=out ? out+b*V : scratch;
        const double* q=neural ? neural+b*V : nullptr;
        const double a=weight ? weight[b] : 1;
        if(mode==0) {
            std::copy_n(prior,V,p);
            for(int i=depth-1;i>=0;i--) {
                const int r=node[i];
                for(int j=0;j<V;j++) p[j]*=offset[r+1]-offset[r];
                for(int k=offset[r];k<offset[r+1];k++) p[word[k]]+=count[k];
                for(int j=0;j<V;j++) p[j]/=denom[r];
            }
        } else {
            if(mode>=2) {
                for(int j=0;j<V;j++) p[j]=prior[j]*(s*a)+q[j]*(16-a);
            } else {
                for(int j=0;j<V;j++) p[j]=prior[j]*s;
            }
            for(int i=depth-1;i>=0;i--) {
                const int r=node[i];
                const double f=gain[i]*(mode>=2 ? a : 1);
                for(int k=offset[r];k<offset[r+1];k++) p[word[k]]+=count[k]*f;
            }
        }
        if(result) {
            if(mode<2)
                for(int j=0;j<V;j++) p[j]=p[j]*a+q[j]*(16-a);
            int best=std::max_element(p,p+V)-p;
            if(mode==3) {
                // Replay in the reference order if the fused score is ambiguous.
                for(int j=0;j<V;j++) {
                    if(j!=best && p[best]-p[j]<=1e-12) {
                        chain(1,0,rows+b,prior,parent,offset,word,count,denom,
                              nullptr,weight+b,q,result+b);
                        best=result[b];
                        break;
                    }
                }
            }
            result[b]=best;
        }
    }
}
