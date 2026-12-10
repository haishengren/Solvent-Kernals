// Independent exact fixed-cavity COSMO response tensor, not part of the library.
// nvcc -O3 -arch=sm_70 -std=c++17 benchmark_cosmo_dense_cuda.cu -lcusolver -lcublas -o dense_cuda
// benchmark_cosmo_dense_cuda.py passes active SWIG quadrature and test charge vectors on stdin.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
using V=std::vector<double>;
constexpr double k_e=14.3996454784255;
static_assert(sizeof(double)==8&&sizeof(std::uint32_t)==4);
void ck(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
void ck(cublasStatus_t s,const char* op){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(op)+": cuBLAS "+std::to_string(s));}
void ck(cusolverStatus_t s,const char* op){if(s!=CUSOLVER_STATUS_SUCCESS)throw std::runtime_error(std::string(op)+": cuSOLVER "+std::to_string(s));}
void sync(){ck(cudaDeviceSynchronize(),"synchronize");}
double elapsed(Clock::time_point s){return std::chrono::duration<double>(Clock::now()-s).count();}
struct Point {double x,y,z,width,weight;};
struct Site { double x,y,z; };
template<class T> T read_one(){T x{};if(!std::cin.read(reinterpret_cast<char*>(&x),sizeof(x)))throw std::runtime_error("truncated fixture");return x;}
template<class T> T* alloc(std::size_t n){T* p=nullptr;ck(cudaMalloc(reinterpret_cast<void**>(&p),sizeof(T)*n),"cudaMalloc");return p;}
template<class T> void upload(T* device,const std::vector<T>& v){ck(cudaMemcpy(device,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"H2D");}
__device__ __forceinline__ double kernel(double width,double r2){
  if(r2==0.)return 1.128379167095512573896*width;
  // At width*r >= 8, erf rounds to one in binary64. No distance cutoff.
  const double r=sqrt(r2),x=width*r;return (x>=8.?1.:erf(x))/r;
}
__global__ void lower_layer(const Point* p,int n,double* a){
  // Each warp writes contiguous rows of one column. POTRF reads only the lower triangle.
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y;
  if(i>=n||j>=n||i<j)return;
  if(i==j){a[static_cast<size_t>(j)*n+i]=1.;return;}
  const Point x=p[i],y=p[j];double dx=x.x-y.x,dy=x.y-y.y,dz=x.z-y.z;
  const double z=x.width*y.width/sqrt(x.width*x.width+y.width*y.width);
  a[static_cast<size_t>(j)*n+i]=x.weight*y.weight*kernel(z,dx*dx+dy*dy+dz*dz);
}
__global__ void make_rhs(const Point* p,const Site* s,int n,int m,double* b){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
  if(i>=n||j>=m)return;
  const Point x=p[i];const Site y=s[j];const double dx=x.x-y.x,dy=x.y-y.y,dz=x.z-y.z;
  b[static_cast<size_t>(j)*n+i]=x.weight*kernel(x.width,dx*dx+dy*dy+dz*dz);
}
struct State{cusolverDnHandle_t solver; cublasHandle_t blas;};
struct Timings{
  double allocation{},assembly{},factor{},contract{},download{},release{};
  std::size_t workspace{},payload{},sampled_device_delta{};
};
// Returns the matrix of potentials (twice the energy quadratic form). Both
// A and B stay on-device: Y=L^-1 B, Phi=-(k f) Y^T Y.
V calculate(State st,const std::vector<Point>& points,const std::vector<Site>& sites,
            double scale,Timings& t){
  const int n=static_cast<int>(points.size()),m=static_cast<int>(sites.size());
  size_t idle,total,min_free;
  ck(cudaMemGetInfo(&idle,&total),"cudaMemGetInfo");min_free=idle;
  auto sample=[&]{size_t free;ck(cudaMemGetInfo(&free,&total),"cudaMemGetInfo");min_free=std::min(min_free,free);};
  auto ts=Clock::now();Point* dp=alloc<Point>(n);Site* ds=alloc<Site>(m);
  double *a=alloc<double>(size_t(n)*n), *b=alloc<double>(size_t(n)*m), *phi=alloc<double>(size_t(m)*m);
  int* info=alloc<int>(1);int lwork=0;
  ck(cusolverDnDpotrf_bufferSize(st.solver,CUBLAS_FILL_MODE_LOWER,n,a,n,&lwork),"POTRF workspace");
  double* w=alloc<double>(std::max(1,lwork));t.workspace=sizeof(double)*std::max(1,lwork);
  t.payload=(size_t(n)*n+size_t(n)*m+size_t(m)*m)*sizeof(double)+n*sizeof(Point)+m*sizeof(Site)+sizeof(int)+t.workspace;
  upload(dp,points);upload(ds,sites);sync();sample();t.allocation=elapsed(ts);
  ts=Clock::now();dim3 block(32,8),grid((n+31)/32,(n+7)/8);
  lower_layer<<<grid,block>>>(dp,n,a);ck(cudaGetLastError(),"assemble A");
  make_rhs<<<dim3((n+127)/128,m),128>>>(dp,ds,n,m,b);ck(cudaGetLastError(),"assemble B");
  sync();sample();t.assembly=elapsed(ts);
  ts=Clock::now();
  ck(cusolverDnDpotrf(st.solver,CUBLAS_FILL_MODE_LOWER,n,a,n,w,lwork,info),"DPOTRF");
  int fail=-1;ck(cudaMemcpy(&fail,info,sizeof(int),cudaMemcpyDeviceToHost),"POTRF info");
  if(fail)throw std::runtime_error("Dpotrf info="+std::to_string(fail));
  sync();sample();t.factor=elapsed(ts);
  ts=Clock::now();const double one=1.,zero=0.,negative=-scale;
  ck(cublasDtrsm(st.blas,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,
                 n,m,&one,a,n,b,n),"DTRSM");
  ck(cublasDgemm(st.blas,CUBLAS_OP_T,CUBLAS_OP_N,m,m,n,&negative,b,n,b,n,&zero,phi,m),"DGEMM");
  sync();sample();t.contract=elapsed(ts);
  ts=Clock::now();V host(size_t(m)*m);
  ck(cudaMemcpy(host.data(),phi,sizeof(double)*host.size(),cudaMemcpyDeviceToHost),"D2H potential tensor");
  t.download=elapsed(ts);ts=Clock::now();
  for(void* mem:{(void*)dp,(void*)ds,(void*)a,(void*)b,(void*)phi,(void*)info,(void*)w})ck(cudaFree(mem),"cudaFree");
  sync();t.release=elapsed(ts);t.sampled_device_delta=idle-min_free;return host;
}
void vec(const V& v){std::cout<<"[";for(size_t i=0;i<v.size();++i){if(i)std::cout<<",";std::cout<<v[i];}std::cout<<"]";}
int main()try{
  char magic[4];std::cin.read(magic,4);
  if(std::string(magic,4)!="CWR1")throw std::runtime_error("expected CWR1 binary fixture on stdin");
  const auto n=read_one<std::uint32_t>(),m=read_one<std::uint32_t>(),nq=read_one<std::uint32_t>();
  const auto eps=read_one<double>(),offset=read_one<double>(),surface_s=read_one<double>();
  if(!n||!m||!nq||n>std::numeric_limits<int>::max()||m>65535||!(eps>=1))throw std::runtime_error("invalid fixture dimensions");
  std::vector<Point> points(n);std::vector<Site> sources(m);std::vector<V> qs(nq,V(m));
  auto raw=Clock::now();
  for(auto& p:points){
    p.x=read_one<double>();p.y=read_one<double>();p.z=read_one<double>();
    p.weight=read_one<double>();p.width=read_one<double>(); // raw exposure until the timed preparation
  }
  for(auto& s:sources){s.x=read_one<double>();s.y=read_one<double>();s.z=read_one<double>();}
  for(auto& q:qs)for(auto& v:q)v=read_one<double>();
  // Timed separately: driver serialization and file/pipe parsing aren't solvers.
  double parse_s=elapsed(raw);auto startup=Clock::now();ck(cudaSetDevice(0),"device");ck(cudaFree(0),"CUDA context");
  State st;ck(cusolverDnCreate(&st.solver),"cuSOLVER handle");ck(cublasCreate(&st.blas),"cuBLAS handle");
  ck(cublasSetMathMode(st.blas,CUBLAS_DEFAULT_MATH),"FP64 BLAS mode");
  double context=elapsed(startup);auto warm=Clock::now();Timings tiny;
  // Warm math libraries/kernels once on a different tiny problem; not the target factor.
  std::vector<Point> wp(40);for(int i=0;i<40;++i)wp[i]={10.*i,0.,0.,1.,.15};
  calculate(st,wp,{{0.,0.,0.},{.5,.5,0.}},1.,tiny);
  double warm_s=elapsed(warm);
  auto ts=Clock::now();Timings t;
  for(auto& p:points)p.weight=std::sqrt(p.weight/(std::sqrt(2./std::acos(-1.))*p.width));
  const double normalize_s=elapsed(ts);
  V phi=calculate(st,points,sources,k_e*(eps-1.)/(eps+offset),t);
  const double prep=elapsed(ts)+surface_s;
  V online(nq),energy(nq);std::vector<V> pot(nq,V(m));
  ts=Clock::now();for(size_t j=0;j<nq;++j){
    for(size_t k=0;k<m;++k)for(size_t i=0;i<m;++i)pot[j][i]+=phi[k*m+i]*qs[j][k];
    for(size_t i=0;i<m;++i)energy[j]+=.5*qs[j][i]*pot[j][i];online[j]=elapsed(ts);
  }
  cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0),"device properties");
  std::cout<<std::setprecision(17)<<"{\"method\":\"dense-cuda\",\"space\":\"Cuda\",\"device\":\""<<prop.name
      <<"\",\"active_points\":"<<n<<",\"sources\":"<<m<<",\"prep_s\":"<<prep<<",\"context_handles_s\":"<<context
      <<",\"first_tiny_solve_s\":"<<warm_s<<",\"fixture_parse_s\":"<<parse_s<<",\"surface_s\":"<<surface_s
      <<",\"normalize_s\":"<<normalize_s<<",\"allocate_h2d_s\":"<<t.allocation<<",\"assembly_s\":"<<t.assembly<<",\"factor_s\":"<<t.factor
      <<",\"contraction_s\":"<<t.contract<<",\"download_s\":"<<t.download<<",\"release_s\":"<<t.release
      <<",\"factor_bytes\":"<<uint64_t(8)*n*n<<",\"workspace_bytes\":"<<t.workspace<<",\"device_payload_bytes\":"<<t.payload
      <<",\"max_sampled_device_delta_bytes\":"<<t.sampled_device_delta<<",\"online_cumulative_s\":";
  vec(online);std::cout<<",\"energy_eV\":";vec(energy);std::cout<<",\"potentials\":[";
  for(size_t j=0;j<nq;++j){if(j)std::cout<<",";vec(pot[j]);}std::cout<<"]}\n";
  ck(cublasDestroy(st.blas),"destroy cuBLAS");ck(cusolverDnDestroy(st.solver),"destroy cuSOLVER");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
