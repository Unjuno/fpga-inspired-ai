// Input and output are batch-major. Each group has four consecutive features.
#include <cstdint>

extern "C" void project(const float* x, const float* centers,
                        const uint8_t* ids, float* y, int batch, int k) {
    alignas(64) float table[24][256];
    for (int b=0; b<batch; ++b) {
        for (int g=0; g<24; ++g) {
            const float* a = x + b*96 + g*4;
            const float* c = centers + g*4*k;
            for (int t=0; t<k; ++t)
                table[g][t] = a[0]*c[t] + a[1]*c[k+t] + a[2]*c[2*k+t] + a[3]*c[3*k+t];
        }
        for (int j=0; j<2048; ++j) {
            float sum = 0;
            for (int g=0; g<24; ++g)
                sum += table[g][ids[24*j+g]];
            y[b*2048+j] = sum;
        }
    }
}
