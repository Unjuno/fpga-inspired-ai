#pragma once
// Stage 381. Keep each reduction in logical order. Parallelize across
// grouped query heads and (for transposed keys) independent token positions.
template<int Heads,bool Transposed>
inline void prefix_attention(float* q,const float* rope,int t,float* a,
                             const float* prefix,float* pool,int budget,const int* index) {
    for(int i=0;i<144;i+=2) {
        float re=q[i],im=q[i+1],c=rope[i%24],s=rope[i%24+1];
        q[i]=re*c-im*s;
        q[i+1]=re*s+im*c;
    }
    for(int g=0;g<2;++g) {
        auto suffix=[&](int plane,int j){return pool+(plane*budget+index[j-64])*24;};
        std::copy_n(q+96+24*g,24,suffix(g,t));
        std::copy_n(q+144+24*g,24,suffix(g+2,t));
        for(int h=2*g;h<2*g+2;h+=Heads) {
            alignas(64) float score[Heads][96];
            auto dot=[&](int j,const float* k){
                for(int u=0;u<Heads;++u) {
                    float sum=0;
                    for(int i=0;i<24;++i) sum+=q[(h+u)*24+i]*k[i];
                    score[u][j]=sum/std::sqrt(24.f);
                }
            };
            const float* key=prefix+g*64*24;
            if constexpr (Transposed) {
                for(int j=0;j<64;j+=16) {
                    __m512 acc[Heads]={};
                    for(int i=0;i<24;++i) {
                        __m512 k=_mm512_loadu_ps(key+i*64+j);
                        for(int u=0;u<Heads;++u)
                            acc[u]=_mm512_add_ps(acc[u],_mm512_mul_ps(k,_mm512_set1_ps(q[(h+u)*24+i])));
                    }
                    for(int u=0;u<Heads;++u)
                        _mm512_store_ps(score[u]+j,_mm512_div_ps(acc[u],_mm512_set1_ps(std::sqrt(24.f))));
                }
            } else {
                for(int j=0;j<64;++j) dot(j,key+j*24);
            }
            for(int j=64;j<=t;++j) dot(j,suffix(g,j));
            float total[Heads]={};
            for(int u=0;u<Heads;++u) {
                float peak=-INFINITY;
                for(int j=0;j<=t;++j) peak=std::max(peak,score[u][j]);
                for(int j=0;j<=t;++j) total[u]+=(score[u][j]=std::exp(score[u][j]-peak));
            }
            float* out=a+h*24;
            std::fill_n(out,Heads*24,0.f);
            auto accumulate=[&](int j,const float* v){
                for(int u=0;u<Heads;++u) {
                    float w=score[u][j]/total[u];
                    for(int i=0;i<24;++i) out[u*24+i]+=w*v[i];
                }
            };
            for(int j=0;j<64;++j) accumulate(j,prefix+((g+2)*64+j)*24);
            for(int j=64;j<=t;++j) accumulate(j,suffix(g+2,j));
        }
    }
}
