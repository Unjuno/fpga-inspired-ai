// One state per rollout. Values are bounded by the Stage 189 projection checks.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>

struct Anchor {
    uint32_t tag;
    int32_t table[384];
    int ids[32];
    int cutoff;
};
struct Cache {
    Anchor slots[4];
    int count = 0;
};
extern "C" Cache* create_cache() { return new Cache; }
extern "C" void destroy_cache(Cache* c) { delete c; }

extern "C" int evaluate(Cache* cache, const int32_t* v, const uint8_t* codes,
                        const uint8_t* bank, const uint8_t* index,
                        const int32_t* x, const int32_t* cuts, const uint8_t* banned) {
    const auto key = [](int score,int id) { return int64_t(score)*2048-id; };
    const auto id_of = [](int64_t k) { return int(uint64_t(-k)&2047); };
    int64_t best = std::numeric_limits<int64_t>::min();
    uint32_t tag = 0;
    if (cache) {
        for (int i=0;i<32;++i) tag |= uint32_t(x[3*i]>=cuts[i])<<i;
        if (cache->count) {
            int distance=33;
            const Anchor* a=nullptr;
            for (int age=0;age<std::min(cache->count,4);++age) {
                const auto& candidate=cache->slots[(cache->count-1-age)%4];
                int d=__builtin_popcount(tag^candidate.tag);
                if (d<distance) { distance=d; a=&candidate; }
            }
            int bound=a->cutoff;
            for (int g=0;g<24;++g) {
                int delta=-65536;
                for (int j=16*g;j<16*g+16;++j)
                    delta=std::max(delta,v[j]-a->table[j]);
                bound+=delta;
            }
            for (int id:a->ids) {
                if (banned[id]) continue;
                int score=0;
                for (int g=0;g<24;++g) score+=v[16*g+index[24*id+g]];
                best=std::max(best,key(score,id));
            }
            // The least key at score bound+1 is 2048*bound+1.
            if (best>int64_t(bound)*2048)
                return 2048+id_of(best);
        }
    }
    int prefix[128];
    for (int p=0;p<128;++p) {
        int sum=0;
        for (int g=0;g<21;++g) sum+=v[16*g+codes[21*p+g]];
        prefix[p]=sum;
    }
    std::array<int64_t,2048> keys;
    for (int id=0;id<2048;++id) {
        int score=prefix[bank[id]];
        for (int g=21;g<24;++g) score+=v[16*g+index[24*id+g]];
        auto k=key(score,id);
        if (cache) keys[id]=k;
        if (!banned[id]) best=std::max(best,k);
    }
    if (cache) {
        std::nth_element(keys.begin(),keys.begin()+32,keys.end(),std::greater<int64_t>());
        auto& a=cache->slots[cache->count++%4];
        a.tag=tag;
        std::copy_n(v,384,a.table);
        for (int i=0;i<32;++i) a.ids[i]=id_of(keys[i]);
        a.cutoff=int((keys[32]+id_of(keys[32]))/2048);
    }
    return id_of(best);
}
