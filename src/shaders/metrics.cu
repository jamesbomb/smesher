extern "C" __global__ void triangle_metrics(const float* p, float* out, unsigned int count) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float* a = p + i*12;
    const float* b = a+4;
    const float* c = a+8;
    float ux=b[0]-a[0], uy=b[1]-a[1], uz=b[2]-a[2];
    float vx=c[0]-a[0], vy=c[1]-a[1], vz=c[2]-a[2];
    float nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    out[i*4] = sqrtf(nx*nx+ny*ny+nz*nz)*0.5f;
    out[i*4+1] = (a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]))/6.0f;
    out[i*4+2] = 0.0f;
    out[i*4+3] = 0.0f;
}
