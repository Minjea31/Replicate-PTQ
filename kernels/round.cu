#ifndef LIMIT
#define LIMIT 8
#endif
#include <cuda_runtime.h>
__global__ void group128(const float* w,const float* f,const float* scales,signed char* out,float* err){
 int r=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
 float x[4];
 #pragma unroll
 for(int i=0;i<4;i++) x[i]=w[r*128+i*32+l];
 float s=scales[r];
 for(int i=0;i<4;i++){
  for(int t=0;t<32;t++){
   int j=i*32+t;
   float v=__shfl_sync(0xffffffff,x[i],t);
   float q=fmaxf(-float(LIMIT),fminf(float(LIMIT-1),rintf(v/s)));
   float a=(v-q*s)/f[j*128+j];
   if(l==t){out[r*128+j]=(signed char)q;err[r*128+j]=a;}
   #pragma unroll
   for(int k=0;k<4;k++) if(k*32+l>j) x[k]-=a*f[j*128+k*32+l];
  }
 }
}
extern "C" void launch(int rows,const float*w,const float*f,const float*s,signed char*q,float*e,cudaStream_t stream){
 group128<<<rows/4,128,0,stream>>>(w,f,s,q,e);
}
