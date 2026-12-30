#include <cstdint>
#include <algorithm>

// Each row is a scaled unigram vector with sorted absolute overrides.
extern "C" void expand_rows(int n,int width,const int64_t* ids,
        const double* base,const double* scale,const int32_t* offsets,
        const uint16_t* words,const double* values,double* out) {
    for(int i=0;i<n;i++,out+=width) {
        const auto r=ids[i];
        for(int j=0;j<width;j++) out[j]=base[j]*scale[r];
        for(int k=offsets[r];k<offsets[r+1];k++) out[words[k]]=values[k];
    }
}

// Stream the mixture through a first-maximum reducer without a dense count row.
extern "C" void winners(int n,int width,const int64_t* ids,
        const double* base,const double* scale,const int32_t* offsets,
        const uint16_t* words,const double* values,const int64_t* w,
        const double* q,int64_t* out) {
    for(int i=0;i<n;i++,q+=width) {
        const auto r=ids[i];
        int k=offsets[r],end=offsets[r+1],best=0;
        double high=-1;
        for(int j=0;j<width;j++) {
            const double p=(k<end && words[k]==j) ? values[k++] : base[j]*scale[r];
            const double score=p*w[i]+q[j]*(16-w[i]);
            if(score>high) { high=score; best=j; }
        }
        out[i]=best;
    }
}
