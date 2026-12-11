#include <cstdint>
#include <algorithm>
#include <random>
#include <vector>
#include <numeric>
extern "C" {
// Highest-pivot GF(2) basis; append label as bit k. Random ordering yields full rank info set when possible.
int isd(const uint64_t* rows, const uint8_t* y, int n, int k, uint64_t seed, int rounds, int* checkpoints, int nc, uint64_t* out, int* errs, int* ranks){
 std::mt19937_64 gen(seed); std::vector<int> ix(n);std::iota(ix.begin(),ix.end(),0); const uint64_t mask=(1ULL<<k)-1;
 uint64_t best=0;int besterr=0;for(int i=0;i<n;i++)besterr+=y[i];int maxrank=0,cp=0;
 for(int t=1;t<=rounds;t++){
  std::shuffle(ix.begin(),ix.end(),gen);uint64_t basis[64]={};int rank=0;
  for(int j:ix){uint64_t z=rows[j]|(uint64_t(y[j])<<k);while(z&mask){int p=63-__builtin_clzll(z&mask);if(!basis[p]){basis[p]=z;rank++;break;}z^=basis[p];}if(rank==k)break;}
  maxrank=std::max(maxrank,rank);
  uint64_t c=0;for(int p=0;p<k;p++)if(basis[p]&&(((basis[p]>>k)^__builtin_parityll(basis[p]&c))&1))c|=1ULL<<p;
  int e=0;for(int i=0;i<n;i++)e+=__builtin_parityll(rows[i]&c)!=y[i];
  if(e<besterr||(e==besterr&&c<best)){best=c;besterr=e;}
  if(cp<nc&&t==checkpoints[cp]){out[cp]=best;errs[cp]=besterr;ranks[cp]=maxrank;cp++;}
 }
 return cp;
}
}
