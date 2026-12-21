#define main trainer_main
#include "../src/train_lewm.c"
#undef main

static uint32_t probe_seed = 42;

static unsigned draw(unsigned limit) {
    probe_seed = probe_seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return (probe_seed >> 8) % limit;
}

static void fill(float *x, size_t count) {
    for (size_t i = 0; i < count; ++i) x[i] = ((int)draw(2048)-1024)/2048.f;
}

static void check_gemm(int bitwise) {
    float max_error = 0.f;
    for (int test = 0; test < 192; ++test) {
        int m=1+draw(78), n=1+draw(83), k=draw(143), ta=test%2, tb=(test/2)%2, add=(test/4)%2;
        int sa=(ta?m:k)+3, sb=(tb?k:n)+5, sc=n+7;
        size_t asz=(size_t)(ta?k:m)*sa+1, bsz=(size_t)(tb?n:k)*sb+1, csz=(size_t)m*sc+1;
        float *a=allocate(asz*sizeof(float)), *b=allocate(bsz*sizeof(float));
        float *c=allocate(csz*sizeof(float)), *expected=allocate(csz*sizeof(float));
        fill(a,asz); fill(b,bsz); fill(c,csz);
        memcpy(expected,c,csz*sizeof(float));
        float alpha=test%3==0 ? 1.f : -0.371f;
        for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
            size_t pos=1+(size_t)i*sc+j;
            float value=add ? expected[pos] : 0.f;
            for (int u=0;u<k;u++) {
                float ax=a[1+(ta?(size_t)u*sa+i:(size_t)i*sa+u)];
                float bx=b[1+(tb?(size_t)j*sb+u:(size_t)u*sb+j)];
                value=fmaf(ax,alpha*bx,value);
            }
            expected[pos]=value;
        }
        mm(ta,tb,m,n,k,alpha,a+1,sa,b+1,sb,add,c+1,sc);
        for (size_t i=0;i<csz;i++) {
            int is_result = i>0 && (i-1)%(size_t)sc<(size_t)n;
            if (!is_result || bitwise) require(c[i]==expected[i], "GEMM result or padding differs");
            else {
                float error=fabsf(c[i]-expected[i]);
                require(error<=2e-6f*fmaxf(1.f,fabsf(expected[i])), "GEMM numeric tolerance exceeded");
                max_error=fmaxf(max_error,error);
            }
        }
        free(a); free(b); free(c); free(expected);
    }
    if (!bitwise) printf("GEMM max absolute error: %.9g\n",max_error);
}

#ifdef LEWM_CPU_OPT
static __attribute__((noinline)) float reference_pixel(const uint8_t *image, int src, int dst, int patch, int j) {
    return pixel(image,src,dst,patch,j);
}

static void check_pixels(void) {
    const int shapes[][3]={{32,32,8},{32,224,14},{224,224,14}};
    for (size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);i++) {
        int src=shapes[i][0], dst=shapes[i][1], patch=shapes[i][2];
        int frames=4, insize=3*src*src, outsize=3*dst*dst;
        Model *model=allocate(sizeof(Model));
        Node *node=allocate(sizeof(Node));
        node->x=allocate((size_t)frames*outsize*sizeof(float));
        model->pixels=node;
        model->rgb=allocate((size_t)frames*insize);
        model->src=src; model->s.side=dst; model->s.patch=patch; model->batch=1;
        for (int p=0;p<frames*insize;p++) model->rgb[p]=(uint8_t)draw(256);
        require(lewm_prepare_pixels(model), "generated pixel path did not dispatch");
        for (int f=0;f<frames;f++) for (int j=0;j<outsize;j++) {
            float reference=reference_pixel(model->rgb+f*insize,src,dst,patch,j);
            require(reference==node->x[(size_t)f*outsize+j], "pixel result differs");
        }
        model->s.patch=1;
        require(!lewm_prepare_pixels(model), "unexpected generated pixel path for new shape");
        free(model->rgb); free(node->x); free(node); free(model);
    }
}
#endif

static double measure(int ta, int tb, int m, int n, int k, int repetitions) {
    int sa=ta?m:k, sb=tb?k:n;
    size_t asz=(size_t)m*k, bsz=(size_t)n*k, csz=(size_t)m*n;
    float *a=allocate(asz*sizeof(float)), *b=allocate(bsz*sizeof(float)), *c=allocate(csz*sizeof(float));
    fill(a,asz); fill(b,bsz);
    mm(ta,tb,m,n,k,1,a,sa,b,sb,0,c,n);
    double start=seconds();
    for (int i=0;i<repetitions;i++) mm(ta,tb,m,n,k,1,a,sa,b,sb,0,c,n);
    const double duration=seconds()-start;
    require(isfinite(c[csz/2]), "nonfinite result from CPU tuner");
    free(a); free(b); free(c);
    return duration;
}

int main(int argc, char **argv) {
#ifdef LEWM_HAVE_SIMD_TILE
    lewm_simd_enabled=lewm_tile_supported();
#endif
    if (argc==2 && !strcmp(argv[1],"--supported")) {
#ifdef LEWM_TILE_ROWS
#ifdef LEWM_HAVE_SIMD_TILE
        return lewm_simd_enabled ? 0 : 77;
#else
        return 77;
#endif
#else
        return 0;
#endif
    }
    if (argc==2 && !strcmp(argv[1],"--check")) {
        check_gemm(0);
        check_pixels();
        puts("CPU kernel differential checks passed");
        return 0;
    }
    if (argc==3 && !strcmp(argv[1],"--score")) {
        double score;
        if (!strcmp(argv[2],"tiny")) {
            score=measure(0,1,544,96,32,220)+measure(0,1,512,32,192,220)
                 +measure(0,1,544,128,32,220)+measure(0,1,17,17,8,12000);
        } else {
            require(!strcmp(argv[2],"lewm"), "unknown CPU tuning workload");
            score=measure(0,1,2056,768,192,8)+measure(0,1,2056,192,768,8)
                 +measure(1,0,768,192,2056,8)+measure(0,1,257,257,64,200);
        }
        printf("%.9f\n",score);
        return 0;
    }
    fputs("Expected --supported, --check, or --score MODEL\n",stderr);
    return 2;
}
