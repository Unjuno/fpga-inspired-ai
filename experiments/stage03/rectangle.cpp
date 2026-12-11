#include <cstdint>
#include <smmintrin.h>
extern "C" int fit_and(const int8_t* mat,int positives,uint16_t* left,uint16_t* right){
 __m128i rows[16],s=_mm_setzero_si128(),z=s,best_s=s;
 for(int i=0;i<16;i++) rows[i]=_mm_loadu_si128((const __m128i*)(mat+16*i));
 int best=0;unsigned gray=0;*left=0;
 for(unsigned i=1;i<65536 && best<positives;i++){
  unsigned b=__builtin_ctz(i);gray^=1u<<b;
  s=(gray&(1u<<b))?_mm_add_epi8(s,rows[b]):_mm_sub_epi8(s,rows[b]);
  auto v=_mm_sad_epu8(_mm_max_epi8(s,z),z);
  int score=(int)_mm_cvtsi128_si64(v)+(int)_mm_cvtsi128_si64(_mm_srli_si128(v,8));
  if(score>best){best=score;best_s=s;*left=gray;}
 }
 *right=(uint16_t)_mm_movemask_epi8(_mm_cmpgt_epi8(best_s,z));return positives-best;
}
