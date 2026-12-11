#include <algorithm>
#include <cstdint>
#include <vector>
#include <numeric>
#include <functional>
extern "C" void batch_topk(const int16_t* xs,const int16_t* w,const int32_t* pos,const int32_t* neg,const int32_t* sums,int n,int d,int v,int bits,int k,int mode,int32_t* ids,int64_t* stats){
 for(int t=0;t<n;++t){const int16_t* x=xs+t*d;int32_t* out=ids+t*k;int64_t* st=stats+t*6;
 int offset=1<<(bits-1);std::vector<int> active(v);std::iota(active.begin(),active.end(),0);std::vector<int32_t> p(v),lower(v),upper(v),ls;ls.reserve(v);
 for(int i=0;i<v;++i)p[i]=-offset*sums[i];
 auto direct=[&](){for(int i:active){int32_t s=0;for(int j=0;j<d;++j)s+=int32_t(w[i*d+j])*x[j];p[i]=s;}st[4]+=int64_t(active.size())*d;};
 bool done=false;
 if(mode==3)direct();else for(int bit=bits-1;bit>=0;--bit){
 std::vector<int> ones;ones.reserve(d);for(int j=0;j<d;++j)if((int(x[j])+offset)&(1<<bit))ones.push_back(j);
 for(int i:active){int32_t s=0;for(int j:ones)s+=w[i*d+j];p[i]+=s*(1<<bit);}
 st[0]+=int64_t(active.size())*d;st[5]+=int64_t(active.size())*ones.size();++st[1];
 if(mode==0||bit==0)continue;int rem=(1<<bit)-1;ls.clear();
 for(int i:active){lower[i]=p[i]+rem*neg[i];upper[i]=p[i]+rem*pos[i];ls.push_back(lower[i]);}
 st[3]+=active.size();std::nth_element(ls.begin(),ls.begin()+k-1,ls.end(),std::greater<int32_t>());int32_t kth=ls[k-1];int old=active.size();active.erase(std::remove_if(active.begin(),active.end(),[&](int i){return upper[i]<kth;}),active.end());st[2]+=old-active.size();
 if((int)active.size()==k&&mode==1){std::sort(active.begin(),active.end());std::copy(active.begin(),active.end(),out);done=true;break;}
 if(mode==2&&st[1]>=3){direct();break;}
 }
 if(!done){std::partial_sort(active.begin(),active.begin()+k,active.end(),[&](int i,int j){return p[i]>p[j]||(p[i]==p[j]&&i<j);});std::sort(active.begin(),active.begin()+k);std::copy(active.begin(),active.begin()+k,out);}
 }
}
// Two-stage dimension slicing, conservative squared Cauchy-Schwarz test.
// w and x are already permuted by a fixed train-only ordering. p is prefix length.
extern "C" void sliced_topk(const int16_t* xs,const int16_t* w,const int64_t* tails,int n,int d,int v,int p,int k,int32_t* ids,int64_t* stats){
 for(int t=0;t<n;++t){const int16_t* x=xs+t*d;int32_t* out=ids+t*k;int64_t* st=stats+t*4;
 std::vector<int32_t> s(v,0);std::vector<int> a(v);std::iota(a.begin(),a.end(),0);int64_t xn=0;for(int j=p;j<d;++j)xn+=int64_t(x[j])*x[j];
 for(int i=0;i<v;++i){int32_t q=0;for(int j=0;j<p;++j)q+=int32_t(w[i*d+j])*x[j];s[i]=q;}
 st[0]=int64_t(v)*p;auto cmp=[&](int i,int j){return s[i]>s[j]||(s[i]==s[j]&&i<j);};
 std::partial_sort(a.begin(),a.begin()+k,a.end(),cmp);
 std::vector<int> keep;keep.reserve(v);
 for(int j=0;j<k;++j){int i=a[j];for(int l=p;l<d;++l)s[i]+=int32_t(w[i*d+l])*x[l];keep.push_back(i);st[0]+=d-p;}
 int32_t threshold=s[keep[0]];for(int i:keep)threshold=std::min(threshold,s[i]);
 // A fixed lower threshold from k exact candidates is valid even if not optimal.
 for(int j=k;j<v;++j){int i=a[j];int64_t gap=int64_t(threshold)-s[i];++st[1];if(gap>0&&gap*gap>xn*tails[i]){++st[2];continue;}for(int l=p;l<d;++l)s[i]+=int32_t(w[i*d+l])*x[l];keep.push_back(i);st[0]+=d-p;}
 st[3]=keep.size();std::partial_sort(keep.begin(),keep.begin()+k,keep.end(),cmp);std::sort(keep.begin(),keep.begin()+k);std::copy(keep.begin(),keep.begin()+k,out);
 }
}
