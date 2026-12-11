#include <cstdint>
#include <tmmintrin.h>
// Row-major 16x16 matrix in {-1,0,+1}; one observation per cell.
extern "C" int fit_xor(const int8_t* mat,int total,uint16_t* left,uint16_t* right){
 __m128i twice[16],z=_mm_setzero_si128(),s=z,best_s=z;
 for(int i=0;i<16;i++){auto r=_mm_loadu_si128((const __m128i*)(mat+16*i));twice[i]=_mm_add_epi8(r,r);s=_mm_add_epi8(s,r);}
 int best=-1;unsigned gray=0;
 for(unsigned i=0;i<32768;i++){
  if(i){unsigned b=__builtin_ctz(i)+1;gray^=1u<<b;s=(gray&(1u<<b))?_mm_sub_epi8(s,twice[b]):_mm_add_epi8(s,twice[b]);}
  auto v=_mm_sad_epu8(_mm_abs_epi8(s),z);int score=(int)_mm_cvtsi128_si64(v)+(int)_mm_cvtsi128_si64(_mm_srli_si128(v,8));
  if(score>best){best=score;*left=gray;best_s=s;if(best==total)break;}
 }
 *right=_mm_movemask_epi8(best_s);return (total-best)/2;
}
