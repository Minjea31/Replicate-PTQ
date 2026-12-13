#include <cuda_fp16.h>
// One warp per row. Each lane reads four consecutive signed codes stored with offset 8.
__global__ void decode(const unsigned short* q,const half* scales,const half* x,const half* bias,half* y,int groups){
 int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
 float acc=0;
 for(int g=0;g<groups;g++){
   int packed=q[(row*groups+g)*32+lane];
   float s=__half2float(scales[row*groups+g]);
   #pragma unroll
   for(int i=0;i<4;i++){
     half w=__float2half(((packed>>(i*4)&15)-8)*s);
     acc+=__half2float(w)*__half2float(x[g*128+lane*4+i]);
   }
 }
 for(int d=16;d;d/=2) acc+=__shfl_down_sync(0xffffffff,acc,d);
 if(lane==0)y[row]=__float2half(acc+(bias?__half2float(bias[row]):0.f));
}
extern "C" void gemv(int m,int n,const unsigned short* q,const half* scales,const half* x,const half* bias,half* y,cudaStream_t stream){
 decode<<<m/4,128,0,stream>>>(q,scales,x,bias,y,n/128);
}
