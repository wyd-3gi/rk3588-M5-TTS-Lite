#include "istft_pocketfft.h"
#define POCKETFFT_CACHE_SIZE 16
#include "pocketfft/pocketfft_hdronly.h"
#include <algorithm>
#include <complex>
#include <vector>
#include <cmath>
#include <stdexcept>
struct PocketIstft::Impl {
 std::vector<double>window,time,energy,values;
 std::vector<std::complex<double>>spectrum;
 int cached_frames=0;
 Impl():window(1920){for(int j=0;j<1920;++j)window[j]=.5-.5*std::cos(2*3.14159265358979323846*j/1920);}
 std::vector<float>run(const std::vector<float>&mag,const std::vector<float>&phase){
  int M=mag.size()/961;if(M<1 || mag.size()!=phase.size() || mag.size()%961)throw std::runtime_error("Invalid spectrum");
  if(M!=cached_frames){spectrum.resize(size_t(16)*961);time.resize(size_t(16)*1920);energy.assign(size_t(M-1)*480+1920,0);values.resize(energy.size());for(int m=0;m<M;++m)for(int j=0;j<1920;++j)energy[size_t(m)*480+j]+=window[j]*window[j];cached_frames=M;}
  std::fill(values.begin(),values.end(),0.);
  for(int first=0;first<M;first+=16){const int batch=std::min(16,M-first);int bad=0;
   #pragma omp parallel for num_threads(4) reduction(|:bad)
   for(int m=0;m<batch;++m)for(int b=0;b<961;++b){size_t at=size_t(b)*M+first+m;float v=std::min(100.f,std::max(1e-12f,mag[at])),a=phase[at];if(!std::isfinite(v)||!std::isfinite(a))bad=1;spectrum[size_t(m)*961+b]={v*std::cos(a),v*std::sin(a)};}
   if(bad)throw std::runtime_error("Non-finite spectrum");
   pocketfft::c2r(pocketfft::shape_t{size_t(batch),1920},pocketfft::stride_t{ptrdiff_t(961*sizeof(std::complex<double>)),ptrdiff_t(sizeof(std::complex<double>))},pocketfft::stride_t{ptrdiff_t(1920*sizeof(double)),ptrdiff_t(sizeof(double))},size_t(1),false,spectrum.data(),time.data(),1.,4);
   for(int m=0;m<batch;++m)for(int j=0;j<1920;++j)values[size_t(first+m)*480+j]+=time[size_t(m)*1920+j]/1920*window[j];
  }
  std::vector<float>out(size_t(M)*480);for(size_t i=0;i<out.size();++i)out[i]=values[i+720]/std::max(energy[i+720],1e-11);return out;
 }
};

PocketIstft::PocketIstft():impl(new Impl){}
PocketIstft::~PocketIstft()=default;
std::vector<float> PocketIstft::run(const std::vector<float>& m,const std::vector<float>& p){return impl->run(m,p);}
