/* Instantiate with LEWM_GEMM, optionally LEWM_GEMM_USE_TILE for the SIMD path. */
LEWM_GEMM(int ta, int tb, int r, int d, int k, float alpha,
          const float *a, int sa, const float *b, int sb, int add, float *c, int sc) {
    enum { K=64, N=64 };
    if (!add) for (int i=0;i<r;i++) memset(c+(size_t)i*sc,0,d*sizeof(float));
    for (int j=0;j<d;j+=N) for (int l=0;l<k;l+=K) {
        float block[K][N];
        int nj=d-j<N?d-j:N, nk=k-l<K?k-l:K;
        for (int u=0;u<nk;u++) for (int v=0;v<nj;v++)
            block[u][v]=alpha*b[tb?(size_t)(j+v)*sb+l+u:(size_t)(l+u)*sb+j+v];
        // A 4 x 16 tile stays in vector registers through the reduction.
        // Tails also cover attention with a non-aligned CLS token.
        int i=0;
#ifdef LEWM_GEMM_USE_TILE
        for (; nj>=LEWM_TILE_COLS && i+LEWM_TILE_ROWS<=r; i+=LEWM_TILE_ROWS) {
            float *dst=c+(size_t)i*sc+j;
            const float *tile_a=a+(ta?(size_t)l*sa+i:(size_t)i*sa+l);
            int v=0;
            for (; v+LEWM_TILE_COLS<=nj; v+=LEWM_TILE_COLS) {
                if (ta) lewm_tile_transposed(nk,tile_a,sa,block,v,dst+v,sc);
                else lewm_tile_normal(nk,tile_a,sa,block,v,dst+v,sc);
            }
            if (v<nj) for (int z=0;z<LEWM_TILE_ROWS;z++) for (int u=0;u<nk;u++) {
                float val=tile_a[ta?(size_t)u*sa+z:(size_t)z*sa+u];
                for (int w=v;w<nj;w++) dst[z*sc+w]+=val*block[u][w];
            }
        }
#endif
        for (; i+3<r; i+=4) {
            float *dst=c+(size_t)i*sc+j;
            int v=0;
            for (; v+15<nj; v+=16) {
                float acc[4][16];
                for (int z=0;z<4;z++) memcpy(acc[z],dst+z*sc+v,sizeof(acc[z]));
                for (int u=0;u<nk;u++) {
                    const float *src=a+(ta?(size_t)(l+u)*sa+i:(size_t)i*sa+l+u);
                    for (int z=0;z<4;z++) {
                        float x=src[ta?z:z*sa];
                        for (int w=0;w<16;w++) acc[z][w]+=x*block[u][v+w];
                    }
                }
                for (int z=0;z<4;z++) memcpy(dst+z*sc+v,acc[z],sizeof(acc[z]));
            }
            if (v<nj) for (int z=0;z<4;z++) for (int u=0;u<nk;u++) {
                float val=a[ta?(size_t)(l+u)*sa+i+z:(size_t)(i+z)*sa+l+u];
                for (int w=v;w<nj;w++) dst[z*sc+w]+=val*block[u][w];
            }
        }
        for (;i<r;i++) {
            float *restrict dst=c+(size_t)i*sc+j;
            for (int u=0;u<nk;u++) {
                float val=a[ta?(size_t)(l+u)*sa+i:(size_t)i*sa+l+u];
                for (int v=0;v<nj;v++) dst[v]+=val*block[u][v];
            }
        }
    }
}
