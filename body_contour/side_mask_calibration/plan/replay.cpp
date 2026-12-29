// frames on stdin: int32 side(0 left,1 right), int32 n, int64 stamp, int32 seq, int32 pad, n*float32[4]
#include <cstdio>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>
#include <memory>
#include <map>
#include "scheme2_pro_filter.hpp"
#include "sun_floor.hpp"
using namespace aps_prox;
struct H{int32_t s,n;int64_t t;int32_t seq,pad;}; 
int main(int c,char**v){ float lowI=std::atof(v[2]); auto g=[&]{std::ifstream i(v[1]);std::stringstream s;s<<i.rdbuf();return RawBandGeometry::from_json_string(s.str());}(); Scheme2ProParams p; std::map<std::pair<int,int>,std::pair<std::unique_ptr<Scheme2ProFilter>,std::unique_ptr<SunFloor>>> M;
 H h; std::vector<float> b; while(fread(&h,sizeof h,1,stdin)==1){ b.resize(h.n*4); if(h.n&&fread(b.data(),16,h.n,stdin)!=(size_t)h.n)break; auto&q=M[{h.seq,h.s}]; if(!q.first){q.first=std::make_unique<Scheme2ProFilter>(g,p);q.second=std::make_unique<SunFloor>();q.second->reset();}
  auto&f=*q.first;auto&s=*q.second; f.begin_scan(); s.begin(); int n=0; for(int i=0;i<h.n;i++){float x=b[4*i],y=b[4*i+1],z=b[4*i+2],I=b[4*i+3]; ++n; s.observe(x,h.s?-y:y,z,I); if(z<0.15f&&I<=lowI)continue; f.observe_valid_point(x,y,z);} s.finish(h.t); f.drop_floor(h.s,[&](double x,double z){return s.is_floor(x,z);}); auto o=f.finish_scan(h.t,n);
  if(o.hit)printf("%d %d %lld 1 %s %.3f %.3f %.3f\n",h.seq,h.s,(long long)h.t,o.hit->layer.c_str(),o.hit->x,o.hit->y,o.hit->z); else printf("%d %d %lld 0\n",h.seq,h.s,(long long)h.t);} }
