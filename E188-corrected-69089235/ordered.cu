#include <cuda_runtime.h>
// One output per thread. All products and additions separately round to nearest.
__global__ void dot(const float *x,const float *w,float *y,int n,int k,int m) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n*m)return;
    float s=0;
    for(int u=0;u<k;++u)
        s=__fadd_rn(s,__fmul_rn(x[(j/m)*k+u],w[(j%m)*k+u]));
    y[j]=s;
}
extern "C" int gpu(const float*x,const float*w,float*y,int n,int k,int m,cudaStream_t stream){
    dot<<<(n*m+127)/128,128,0,stream>>>(x,w,y,n,k,m);
    return cudaGetLastError();
}
extern "C" void cpu(const float*x,const float*w,float*y,int n,int k,int m){
    float wt[90][81];
    for(int u=0;u<k;u++)for(int j=0;j<m;j++)wt[u][j]=w[j*k+u];
    for(int i=0;i<n;i++){
        float s[81]={};
        for(int u=0;u<k;u++)for(int j=0;j<m;j++)s[j]+=x[i*k+u]*wt[u][j];
        for(int j=0;j<m;j++)y[i*m+j]=s[j];
    }
}
