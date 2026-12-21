// cc -O3 -std=c11 -ffp-contract=fast train_lewm.c -lm -o train_lewm
// Standalone C11 CPU backend. Build with -DUSE_BLAS for an optional SGEMM.
#define _POSIX_C_SOURCE 200809L
// LeWorldModel (Maes et al.). Shared, fixed-shape training graph for C and CUDA.
// Row-major activations. Parameter order follows CleanJepa's named_parameters().
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef float real;

enum { T = 3, F = 4, SKIP = 5, A = 10, MAXOPS = 4096 };
typedef struct {
    int side, patch, d, depth, heads, layers, ph, dh, mlp, proj, dirs, published;
} Shape;
static Shape tiny = {32,8,32,2,4,2,2,16,64,64,64,0};
static Shape clean = {224,14,192,12,3,6,16,64,2048,2048,1024,0};

typedef enum { INPUT, EMBED, LINEAR, LN, BN, GELU, SILU, ATTN, CLS, ADD, HISTORY,
               MODULATE, GATE } Kind;
typedef enum { UNIFORM, ZERO, ONE, NORMAL } Init;

typedef struct Node {
    Kind kind;
    struct Node *a, *b, *c;
    int rows, dim, aux, heads, drop, bias, add;
    size_t off, extra, par, run, grad;
    float eps;
    real *x, *g, *cache;
    float *stats;
} Node;
typedef struct { size_t n; Init init; float scale; } Part;
typedef struct {
    Shape s;
    int batch, n, np;
    Node nodes[MAXOPS], *pixels, *actions, *z, *pred;
    Part parts[2*MAXOPS];
    size_t weights, activations, gradients, scratch, stats, buffers;
    float *w, *dw, *m, *v, *bn, *aux, *metrics, *dirs, *projected, *dproj;
    real *arena, *grads, *work;
    uint8_t *rgb;
    float *act;
    int src;
    unsigned *rng;
    float dropout;
} Model;

static void require(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "lewm: %s\n", why); exit(1); }
}
static size_t larger(size_t a, size_t b) { return a > b ? a : b; }
static size_t align_count(size_t n) { return (n + 127) & ~(size_t)127; }
static size_t count(const Node *o) { return (size_t)o->rows * o->dim; }
static inline uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static inline float uniform01(uint32_t x) {
    return ((mix(x) >> 9) + 0.5f) * (1.0f / 8388608.0f);
}
static inline float gaussian(uint32_t seed, uint32_t i) {
    return sqrtf(-2.f * logf(uniform01(seed + 2*i))) *
           cosf(6.28318530718f * uniform01(seed + 2*i+1));
}
static inline float mask(float rate, uint32_t seed, uint32_t i) {
    return rate == 0 ? 1.f : (uniform01(seed + i) >= rate ? 1.f/(1.f-rate) : 0.f);
}
// Index one patch in the same [channel,y,x] order as the Conv2d weights.
static inline float pixel(const uint8_t *image, int src, int dst, int patch, int i) {
    int k = i / (3*patch*patch), c = i / (patch*patch) % 3;
    int y = k / (dst/patch)*patch + i/patch%patch, x = k % (dst/patch)*patch + i%patch;
    float p;
    if (src == dst) p = image[(y*src+x)*3+c];
    else {
        float fy = fmaxf(0, (y+.5f)*src/dst-.5f), fx = fmaxf(0, (x+.5f)*src/dst-.5f);
        int y0 = (int)fy, x0 = (int)fx, y1 = y0+(y0+1<src), x1 = x0+(x0+1<src);
        fy -= y0; fx -= x0;
        float a = image[(y0*src+x0)*3+c]*(1-fx) + image[(y0*src+x1)*3+c]*fx;
        float b = image[(y1*src+x0)*3+c]*(1-fx) + image[(y1*src+x1)*3+c]*fx;
        p = a*(1-fy) + b*fy;
    }
    float mu = c==0 ? .485f : c==1 ? .456f : .406f;
    float sd = c==0 ? .229f : c==1 ? .224f : .225f;
    return (p*(1.f/255.f)-mu)/sd;
}

static size_t param(Model *m, size_t n, Init init, float scale) {
    require(m->np < 2*MAXOPS, "too many parameter arrays");
    Part *p = m->parts + m->np++;
    p->n = n; p->init = init; p->scale = scale;
    m->weights += n;
    return m->weights - n;
}
static Node *node(Model *m, Kind op, Node *a, int rows, int d) {
    require(m->n < MAXOPS, "model exceeds graph capacity");
    Node *x = m->nodes + m->n++;
    x->kind = op; x->a = a; x->rows = rows; x->dim = d;
    x->off = m->activations;
    m->activations += align_count(count(x));
    return x;
}
static Node *unary(Model *m, Kind op, Node *a) { return node(m,op,a,a->rows,a->dim); }
static size_t affine(Model *m, int in, int out, int bias, int zero) {
    float scale = 1.f/sqrtf((float)in);
    size_t off = param(m,(size_t)in*out,zero ? ZERO : UNIFORM,scale);
    if (bias) param(m,out,zero ? ZERO : UNIFORM,scale);
    return off;
}
static Node *linear(Model *m, Node *a, int d, int bias, int drop) {
    Node *o = node(m,LINEAR,a,a->rows,d);
    o->par = affine(m,a->dim,d,bias,0); o->drop = drop; o->bias = bias;
    return o;
}
static Node *norm(Model *m, Node *a, float eps, int affine_norm, int batch) {
    Node *o = unary(m,batch ? BN : LN,a);
    o->eps = eps; o->bias = affine_norm;
    if (affine_norm) {
        o->par = param(m,o->dim,ONE,1);
        param(m,o->dim,ZERO,0);
    }
    o->extra = m->stats;
    m->stats += 2*(batch ? o->dim : o->rows);
    if (batch) { o->run = m->buffers; m->buffers += 2*o->dim; }
    return o;
}
static Node *attention(Model *m, Node *qkv, int heads, int len, int causal, int last) {
    int rows = last ? qkv->rows/len : qkv->rows;
    Node *o = node(m,ATTN,qkv,rows,qkv->dim/3);
    o->aux = len; o->heads = heads; o->drop = causal;
    o->extra = m->activations;
    size_t scores = (size_t)heads*rows*len;
    m->activations += align_count(scores);
    m->scratch = larger(m->scratch, scores*2);
    return o;
}
static Node *add(Model *m, Node *a, Node *b) {
    Node *x = unary(m,ADD,a); x->b = b; return x;
}
static Node *project(Model *m, Node *a) {
    Node *x = linear(m,a,m->s.proj,1,0);
    x = norm(m,x,1e-5f,1,1);
    return linear(m,unary(m,GELU,x),m->s.d,1,0);
}
static Node *modulate(Model *m, Node *x, Node *ada, int offset) {
    Node *y = unary(m,MODULATE,norm(m,x,1e-6f,0,0));
    y->b = ada; y->aux = offset;
    return norm(m,y,1e-5f,1,0);
}
static Node *gate(Model *m, Node *x, Node *y, Node *ada, int offset) {
    Node *z = unary(m,GATE,x); z->b = y; z->c = ada; z->aux = offset; return z;
}

// Assign reverse-pass storage by lifetime. Only residuals, targets and the
// action conditioning path need accumulation. No activation-sized gradient clear.
static void plan_gradients(Model *m) {
    size_t slot[MAXOPS], cap[MAXOPS], top = 0;
    int free_slot[MAXOPS] = {0}, where[MAXOPS] = {0}, used = 0;
    for (int i = m->n; i >= 0; --i) {
        Node *o = i == m->n ? NULL : m->nodes+i;
        Node *inputs[] = {o ? o->a : m->pred, o ? o->b : m->z, o ? o->c : NULL};
        for (int j=0; j<3; j++) {
            Node *x = inputs[j];
            if (!x || x->kind==INPUT) continue;
            if (where[x-m->nodes]) {
                if (j==0) o->add = 1;
                else require(o->kind==GATE || o->kind==MODULATE, "unexpected shared input");
                continue;
            }
            size_t want = align_count(count(x));
            int best = -1;
            for (int s=0; s<used; s++)
                if (free_slot[s] && cap[s]>=want && (best<0 || cap[s]<cap[best])) best=s;
            if (best<0) {
                best=used++; slot[best]=top; cap[best]=want; top+=want;
            }
            free_slot[best]=0; where[x-m->nodes]=best+1; x->grad=slot[best];
        }
        if (o && o->kind!=INPUT) {
            require(where[i]>0, "orphan activation");
            free_slot[where[i]-1]=1;
        }
    }
    m->gradients=top;
}

static void build(Model *m, Shape s, int batch) {
    int d=s.d, n=1+(s.side/s.patch)*(s.side/s.patch), frames=batch*F;
    int k=3*s.patch*s.patch;
    float eps=s.published ? 1e-12f : 1e-5f;
    m->s=s; m->batch=batch;
    m->pixels=node(m,INPUT,NULL,frames*(n-1),k);
    m->actions=node(m,INPUT,NULL,batch*T,A);
    size_t cls=param(m,d,NORMAL,.02f);
    param(m,(size_t)n*d,NORMAL,.02f);
    Node *x=node(m,EMBED,linear(m,m->pixels,d,1,0),frames*n,d);
    x->par=cls; x->aux=n;
    for (int l=0; l<s.depth; l++) {
        int last=l==s.depth-1;
        Node *qkv=linear(m,norm(m,x,eps,1,0),3*d,1,0);
        Node *h=attention(m,qkv,s.heads,n,0,last);
        // Only CLS reaches the projector. All keys and values still receive gradients.
        if (last) { x=node(m,CLS,x,frames,d); x->aux=n; }
        x=add(m,x,linear(m,h,d,1,0));
        h=linear(m,norm(m,x,eps,1,0),4*d,1,0);
        x=add(m,x,linear(m,unary(m,GELU,h),d,1,0));
    }
    m->z=project(m,norm(m,x,eps,1,0));
    Node *a=m->actions;
    if (s.published) a=linear(m,a,A,1,0);
    a=linear(m,a,s.published ? 4*d : d,1,0);
    a=linear(m,unary(m,SILU,a),d,1,0);
    Node *cond=unary(m,SILU,a);
    x=node(m,HISTORY,m->z,batch*T,d); x->par=param(m,T*d,NORMAL,.02f);
    for (int l=0; l<s.layers; l++) {
        Node *ada=node(m,LINEAR,cond,batch*T,6*d);
        ada->bias=1;
        Node *h=modulate(m,x,ada,0);
        h=linear(m,h,3*s.ph*s.dh,0,0);
        h=attention(m,h,s.ph,T,1,0);
        x=gate(m,x,linear(m,h,d,1,1),ada,2);
        h=linear(m,modulate(m,x,ada,3),s.mlp,1,0);
        h=unary(m,GELU,h); h->drop=1;  // MLP dropout follows the nonlinearity.
        h=linear(m,h,d,1,1);
        x=gate(m,x,h,ada,5);
        ada->par=affine(m,d,6*d,1,1);
    }
    m->pred=project(m,norm(m,x,1e-5f,1,0));
    plan_gradients(m);
    m->scratch=larger(m->scratch,(size_t)batch*T*s.mlp);
    m->scratch=larger(m->scratch,(size_t)frames*d*2);
}
#ifdef USE_BLAS
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

static const char *backend =
#ifdef USE_BLAS
    "c-blas";
#elif defined(_OPENMP)
    "c-openmp";
#else
    "c";
#endif
static void *allocate(size_t bytes) {
    void *p=calloc(1,bytes); require(p!=NULL,"out of memory"); return p;
}
static void release(void *p) { free(p); }
static void upload(void *p, const void *q, size_t n) { memcpy(p,q,n); }
static void download(void *p, const void *q, size_t n) { memcpy(p,q,n); }
static void sync_device(void) {}

// C = alpha * op(A) op(B) + add*C. Pack B panels to make the inner loop
// independent, contiguous and vectorizable even when multiplying by W^T.
static void mm(int ta, int tb, int r, int d, int k, float alpha,
               const float *a, int sa, const float *b, int sb, int add, float *c, int sc) {
#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor,ta?CblasTrans:CblasNoTrans,tb?CblasTrans:CblasNoTrans,
                r,d,k,alpha,a,sa,b,sb,(float)add,c,sc);
#else
#ifdef _OPENMP
    // A worker owns every K panel of its output rows. No partial sums
    // cross threads, so the accumulation order is identical to serial C.
    if (r>=64 && (size_t)r*d*k>=4000000 && !omp_in_parallel()) {
        int chunk=r>=1024?64:16;
        #pragma omp parallel for schedule(static)
        for (int i=0;i<r;i+=chunk)
            mm(ta,tb,r-i<chunk?r-i:chunk,d,k,alpha,a+(size_t)i*(ta?1:sa),sa,b,sb,
               add,c+(size_t)i*sc,sc);
        return;
    }
#endif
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
#endif
}

static void dense(Model *m, Node *o, int back, float rate, uint32_t seed) {
    Node *a=o->a;
    int r=o->rows, k=a->dim, d=o->dim;
    float *w=m->w+o->par, *dw=m->dw+o->par;
    size_t off=(size_t)d*k;
    if (!back) {
        mm(0,1,r,d,k,1,a->x,k,w,k,0,o->x,d);
        if (o->bias) for (int i=0;i<r;i++) for (int j=0;j<d;j++) {
            size_t t=(size_t)i*d+j;
            o->x[t]=(o->x[t]+w[off+j])*mask(rate,seed,(uint32_t)t);
        }
    } else {
        if (o->bias) {
            memset(dw+off,0,d*sizeof(float));
            for (int i=0;i<r;i++) for (int j=0;j<d;j++) {
                size_t t=(size_t)i*d+j;
                if (rate) o->g[t]*=mask(rate,seed,(uint32_t)t);
                dw[off+j]+=o->g[t];
            }
        }
        mm(1,0,d,k,r,1,o->g,d,a->x,k,0,dw,k);
        if (a->kind!=INPUT) mm(0,0,r,k,d,1,o->g,d,w,k,o->add,a->g,k);
    }
}

static void normalization(Model *m, Node *o, int back, int training) {
    int bn=o->kind==BN, dim=o->dim, groups=bn?dim:o->rows, len=bn?o->rows:dim;
    float *w=m->w+o->par, *dw=m->dw+o->par, *running=m->bn+o->run;
    if (back && o->bias) memset(dw,0,2*dim*sizeof(float));
    for (int i=0;i<groups;i++) {
        int base=bn?i:i*dim, stride=bn?dim:1;
        float mu, inv;
        if (!back) {
            if (bn && !training) {
                mu=running[i]; inv=1.f/sqrtf(running[i+dim]+o->eps);
            } else {
                double sum=0, ss=0;
                for (int j=0;j<len;j++) sum+=o->a->x[base+j*stride];
                mu=(float)(sum/len);
                for (int j=0;j<len;j++) {
                    float v=o->a->x[base+j*stride]-mu; ss+=v*v;
                }
                inv=1.f/sqrtf((float)(ss/len)+o->eps);
                if (bn) {
                    running[i]=.9f*running[i]+.1f*mu;
                    running[i+dim]=.9f*running[i+dim]+.1f*(float)(ss/(len-1));
                }
            }
            o->stats[i]=mu; o->stats[i+groups]=inv;
            for (int j=0;j<len;j++) {
                int p=base+j*stride, c=bn?i:j;
                float z=(o->a->x[p]-mu)*inv;
                o->x[p]=o->bias?z*w[c]+w[c+dim]:z;
            }
        } else {
            mu=o->stats[i]; inv=o->stats[i+groups];
            double d1=0, d2=0;
            for (int j=0;j<len;j++) {
                int p=base+j*stride, c=bn?i:j;
                float z=(o->a->x[p]-mu)*inv, g=o->g[p];
                if (o->bias) { dw[c]+=g*z; dw[c+dim]+=g; g*=w[c]; }
                d1+=g; d2+=g*z;
            }
            for (int j=0;j<len;j++) {
                int p=base+j*stride, c=bn?i:j;
                float z=(o->a->x[p]-mu)*inv, g=o->g[p]*(o->bias?w[c]:1.f);
                o->a->g[p]=(o->add?o->a->g[p]:0.f)+inv*(g-(float)(d1/len)-z*(float)(d2/len));
            }
        }
    }
}

static void attend(Model *m, Node *o, int back, float rate, uint32_t seed) {
    int n=o->aux, d=o->dim, h=o->heads, k=d/h, b=o->a->rows/n, q=o->rows/b;
    float scale=1.f/sqrtf((float)k);
    if (back && q<n) memset(o->a->g,0,count(o->a)*sizeof(float));
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(n>=64)
#endif
    for (int f=0;f<b;f++) for (int j=0;j<h;j++) {
        size_t in=(size_t)f*n*3*d+j*k, out=(size_t)f*q*d+j*k, pos=(size_t)(f*h+j)*q*n;
        float *Q=o->a->x+in, *K=Q+d, *V=K+d, *prob=o->cache+pos;
        // Each (frame, head) owns two score matrices in the scratch arena.
        float *scratch=m->work+2*pos, *P=rate?scratch:prob, *ds=scratch+q*n;
        if (!back) {
            mm(0,1,q,n,k,scale,Q,3*d,K,3*d,0,prob,n);
            for (int i=0;i<q;i++) {
                int end=o->drop?i+1:n;
                float *row=prob+i*n, mx=row[0], sum=0;
                for (int t=1;t<end;t++) mx=fmaxf(mx,row[t]);
                for (int t=0;t<end;t++) sum+=(row[t]=expf(row[t]-mx));
                for (int t=0;t<n;t++) row[t]=t<end?row[t]/sum:0.f;
            }
        }
        if (rate) for (int i=0;i<q*n;i++) P[i]=prob[i]*mask(rate,seed,(uint32_t)(pos+i));
        if (!back) mm(0,0,q,k,n,1,P,n,V,3*d,0,o->x+out,d);
        else {
            float *go=o->g+out, *g=o->a->g+in;
            mm(1,0,n,k,q,1,P,n,go,d,0,g+2*d,3*d);
            mm(0,1,q,n,k,1,go,d,V,3*d,0,ds,n);
            for (int i=0;i<q;i++) {
                float dot=0;
                for (int t=i*n;t<(i+1)*n;t++) {
                    ds[t]*=mask(rate,seed,(uint32_t)(pos+t)); dot+=ds[t]*prob[t];
                }
                for (int t=i*n;t<(i+1)*n;t++) ds[t]=scale*prob[t]*(ds[t]-dot);
            }
            mm(0,0,q,k,n,1,ds,n,K,3*d,0,g,3*d);
            mm(1,0,n,k,q,1,ds,n,Q,3*d,0,g+d,3*d);
        }
    }
}

static void element(Model *m, Node *o, int back, float rate, uint32_t seed) {
    Node *a=o->a, *b=o->b;
    int d=o->dim;
    float *w=m->w+o->par, *dw=m->dw+o->par;
    if (back) {
        if (o->kind==EMBED) memset(dw,0,(o->aux+1)*d*sizeof(float));
        if (o->kind==HISTORY) memset(dw,0,T*d*sizeof(float));
        if (o->kind==CLS) memset(a->g,0,count(a)*sizeof(float));
    }
#ifdef _OPENMP
    #pragma omp parallel for if(count(o)>=65536 && (o->kind==GELU || o->kind==ADD))
#endif
    for (size_t i=0;i<count(o);i++) {
        size_t r=i/d, j=i%d, p;
        float x, z, g=back?o->g[i]:0.f;
        switch (o->kind) {
        case EMBED:
            p=(1+r%o->aux)*d+j;
            if (r%o->aux==0) {
                if (!back) o->x[i]=w[j]+w[p];
                else { dw[j]+=g; dw[p]+=g; }
            } else {
                size_t patch=i-(r/o->aux+1)*d;
                if (!back) o->x[i]=a->x[patch]+w[p];
                else { a->g[patch]=g; dw[p]+=g; }
            }
            break;
        case CLS:
            p=r*o->aux*d+j;
            if (!back) o->x[i]=a->x[p]; else a->g[p]=g;
            break;
        case HISTORY:
            p=i+(r/T)*d;
            if (!back) o->x[i]=a->x[p]+w[i%(T*d)];
            else { a->g[p]+=g; dw[i%(T*d)]+=g; }
            break;
        case ADD:
            if (!back) o->x[i]=a->x[i]+b->x[i];
            else a->g[i]=b->g[i]=g;
            break;
        case MODULATE:
            p=(6*r+o->aux)*d+j;
            if (!back) o->x[i]=a->x[i]*(1+b->x[p+d])+b->x[p];
            else { a->g[i]=g*(1+b->x[p+d]); b->g[p]=g; b->g[p+d]=g*a->x[i]; }
            break;
        case GATE:
            p=(6*r+o->aux)*d+j;
            if (!back) o->x[i]=a->x[i]+b->x[i]*o->c->x[p];
            else { a->g[i]=g; b->g[i]=g*o->c->x[p]; o->c->g[p]=g*b->x[i]; }
            break;
        case GELU:
            x=a->x[i]; z=.5f*(1+erff(.70710678118655f*x));
            if (!back) o->x[i]=x*z*mask(rate,seed,(uint32_t)i);
            else a->g[i]=g*mask(rate,seed,(uint32_t)i)*(z+.39894228040143f*x*expf(-.5f*x*x));
            break;
        case SILU:
            x=a->x[i]; z=1/(1+expf(-x));
            if (!back) o->x[i]=x*z; else a->g[i]=g*z*(1+x*(1-z));
            break;
        default: require(0,"unknown operation");
        }
    }
}

static void prepare(Model *m) {
    int size=m->s.side, stride=3*size*size;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(size>=128)
#endif
    for (int f=0;f<m->batch*F;f++)
        for (int j=0;j<stride;j++)
            m->pixels->x[(size_t)f*stride+j]=pixel(m->rgb+(size_t)f*3*m->src*m->src,
                                                  m->src,size,m->s.patch,j);
    memcpy(m->actions->x,m->act,count(m->actions)*sizeof(float));
}

static void objective(Model *m, int training) {
    int b=m->batch, d=m->s.d, p=m->s.dirs;
    float *z=m->z->x, *dz=m->z->g, *dirs=m->dirs;
    double mse=0, reg=0;
    for (int i=0;i<p;i++) {
        float ss=0;
        for (int j=0;j<d;j++) {
            float x=gaussian(*m->rng,i*d+j);
            dirs[i*d+j]=x; ss+=x*x;
        }
        for (int j=0;j<d;j++) dirs[i*d+j]/=sqrtf(ss);
    }
    mm(0,1,b*F,p,d,1,z,d,dirs,d,0,m->projected,p);
    // One trig pair per sample. Powers of exp(i * dt * x) visit all 16
    // nonzero trapezoid knots, without materializing a [B,F,P,17] tensor.
    float *co=m->work, *si=co+b, *cs=si+b, *sn=cs+b;
    for (int t=0;t<F;t++) for (int u=0;u<p;u++) {
        int first=t*p+u;
        for (int i=0;i<b;i++) {
            int idx=first+i*F*p;
            float v=m->projected[idx]*.1875f;
            co[i]=cosf(v); si[i]=sinf(v); cs[i]=1; sn[i]=0; m->dproj[idx]=0;
        }
        for (int l=1;l<=16;l++) {
            float k=l*.1875f, phi=expf(-.5f*k*k), wt=(l==16?.1875f:.375f)*phi;
            double re=0, im=0;
            for (int i=0;i<b;i++) {
                float c=cs[i];
                cs[i]=co[i]*c-si[i]*sn[i]; sn[i]=si[i]*c+co[i]*sn[i];
                re+=cs[i]; im+=sn[i];
            }
            float x=(float)(re/b)-phi, y=(float)(im/b);
            reg+=wt*(x*x+y*y);
            float scale=2*.09f*wt*k/(F*p);
            for (int i=0;i<b;i++) m->dproj[first+i*F*p]+=scale*(y*cs[i]-x*sn[i]);
        }
    }
    if (training) mm(0,0,b*F,d,p,1,m->dproj,p,dirs,d,0,dz,d);
    for (size_t i=0;i<count(m->pred);i++) {
        size_t j=i+(1+i/(T*d))*d;
        float delta=m->pred->x[i]-z[j];
        mse+=delta*delta;
        if (training) {
            float g=2*delta/count(m->pred);
            m->pred->g[i]=g; dz[j]-=g;
        }
    }
    m->metrics[0]=(float)(mse/count(m->pred));
    m->metrics[1]=(float)(reg*b/(F*p));
}
static void update(Model *m, int step, float lr) {
    double ss=0;
    for (size_t i=0;i<m->weights;i++) ss+=(double)m->dw[i]*m->dw[i];
    float norm=(float)sqrt(ss), scale=fminf(1,1.f/(norm+1e-6f));
    require(isfinite(norm),"nonfinite gradient norm");
    m->metrics[2]=norm;
    float cm=1.f/(1.f-(float)pow(.9,step+1)), cv=1.f/(1.f-(float)pow(.999,step+1));
    for (size_t i=0;i<m->weights;i++) {
        float g=m->dw[i]*scale;
        float a=m->m[i]=.9f*m->m[i]+.1f*g;
        float v=m->v[i]=.999f*m->v[i]+.001f*g*g;
        m->w[i]=m->w[i]*(1-lr*.001f)-lr*(a*cm)/(sqrtf(v*cv)+1e-8f);
    }
}

// Host driver shared by both executables. No runtime framework or Python.
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *map, *pixels;
    const uint32_t *train, *val;
    const float *actions;
    size_t bytes;
    uint32_t size, rows, nt, nv;
} Data;

static Data dataset(const char *path) {
    Data d;
    struct stat st;
    int fd=open(path,O_RDONLY);
    require(fd>=0 && fstat(fd,&st)==0 && st.st_size>=80,"cannot open packed data");
    d.bytes=(size_t)st.st_size;
    d.map=(const uint8_t *)mmap(NULL,d.bytes,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    require(d.map!=MAP_FAILED && !memcmp(d.map,"PUSHT01",8),"expected pack.py data");
    const uint32_t *h=(const uint32_t *)(d.map+8);
    d.size=h[0]; d.rows=h[1]; d.nt=h[2]; d.nv=h[3];
    require(d.size && d.size<=1024 && d.nt && d.nv && d.rows>=F*SKIP &&
            d.bytes==80+4*((size_t)d.nt+d.nv)+(size_t)d.rows*(8+3*d.size*d.size),
            "invalid packed data size");
    d.train=(const uint32_t *)(d.map+80);
    d.val=d.train+d.nt; d.actions=(const float *)(d.val+d.nv);
    d.pixels=(const uint8_t *)(d.actions+2*(size_t)d.rows);
    return d;
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static void init_model(Model *m, int src, unsigned seed) {
    size_t bytes=m->weights*sizeof(float);
    float *w=(float *)malloc(bytes), *bn=(float *)calloc(m->buffers,sizeof(float));
    require(w && bn,"out of host memory");
    size_t pos=0;
    for (int i=0;i<m->np;i++) {
        Part part=m->parts[i];
        for (size_t j=0;j<part.n;j++,pos++) {
            uint32_t idx=(uint32_t)pos;
            switch (part.init) {
            case NORMAL: w[pos]=gaussian(seed,idx)*part.scale; break;
            case UNIFORM: w[pos]=(2*uniform01(seed+idx)-1)*part.scale; break;
            case ONE: w[pos]=1; break;
            case ZERO: w[pos]=0; break;
            }
        }
    }
    for (size_t i=0;i<m->buffers;i++) bn[i]=(float)((i/m->s.proj)%2);
    m->w=(float *)allocate(bytes);
    m->m=(float *)allocate(bytes);
    m->v=(float *)allocate(bytes);
    m->dw=(float *)allocate(bytes);
    m->bn=(float *)allocate(m->buffers*sizeof(float));
    upload(m->w,w,bytes);
    upload(m->bn,bn,m->buffers*sizeof(float));
    free(w); free(bn);
    m->arena=(real *)allocate(sizeof(real)*m->activations);
    m->grads=(real *)allocate(sizeof(real)*m->gradients);
    m->work=(real *)allocate(sizeof(real)*m->scratch);
    m->aux=(float *)allocate(sizeof(float)*m->stats);
    m->metrics=(float *)allocate(4*sizeof(float));
    m->dirs=(float *)allocate(sizeof(float)*(size_t)m->s.dirs*m->s.d);
    size_t projects=sizeof(float)*(size_t)m->batch*F*m->s.dirs;
    m->projected=(float *)allocate(projects);
    m->dproj=(float *)allocate(projects);
    m->src=src;
    m->rgb=(uint8_t *)allocate((size_t)m->batch*F*src*src*3);
    m->act=(float *)allocate((size_t)m->batch*T*A*sizeof(float));
    m->rng=(unsigned *)allocate(sizeof(unsigned));
    for (int i=0;i<m->n;i++) {
        Node *o=m->nodes+i;
        o->x=m->arena+o->off;
        o->g=o->kind==INPUT ? NULL : m->grads+o->grad;
        if (o->kind==ATTN) o->cache=m->arena+o->extra;
        if (o->kind==LN || o->kind==BN) o->stats=m->aux+o->extra;
    }
}
static void cleanup(Model *m) {
    void *all[]={m->w,m->m,m->v,m->dw,m->bn,m->arena,m->grads,m->work,m->aux,
                 m->metrics,m->dirs,m->projected,m->dproj,m->rgb,m->act,m->rng};
    for (size_t i=0;i<sizeof(all)/sizeof(*all);i++) release(all[i]);
}

static void pass(Model *m, int back, int training) {
    for (int j=0;j<m->n;j++) {
        Node *o=m->nodes+(back?m->n-1-j:j);
        float rate=training && o->drop ? m->dropout : 0;
        unsigned salt=mix((uint32_t)(o-m->nodes)+1);
        salt^=*m->rng;
        switch (o->kind) {
        case INPUT: break;
        case LINEAR: dense(m,o,back,rate,salt); break;
        case LN: case BN: normalization(m,o,back,training); break;
        case ATTN: attend(m,o,back,rate,salt); break;
        default: element(m,o,back,rate,salt);
        }
    }
}
static void compute(Model *m, int training) {
    prepare(m);
    pass(m,0,training);
    objective(m,training);
    if (training) pass(m,1,1);
}

static void file_io(FILE *f, void *p, size_t n, int save) {
    require((save?fwrite(p,1,n,f):fread(p,1,n,f))==n,"short file read/write");
}
static void array_io(FILE *f, float *x, size_t n, int save) {
    size_t cap=n<(1<<20)?n:(1<<20);
    float *host=(float *)malloc(cap*sizeof(float));
    require(host!=NULL,"out of host memory");
    for (size_t i=0;i<n;i+=cap) {
        size_t bytes=sizeof(float)*(n-i<cap?n-i:cap);
        if (save) download(host,x+i,bytes);
        file_io(f,host,bytes,save);
        if (!save) upload(x+i,host,bytes);
    }
    free(host);
}
typedef struct {
    char magic[8];
    Shape s;
    int batch, steps;
    uint32_t seed;
    float lr, dropout;
    uint8_t identity[32];
} Run;
static int checkpoint(Model *m, const char *path, Run run, int step, int save, int raw) {
    char tmp[4096];
    int len=snprintf(tmp,sizeof(tmp),"%s.tmp.%ld",path,(long)getpid());
    require(len>0 && len<(int)sizeof(tmp),"path too long");
    FILE *f=fopen(save?tmp:path,save?"wbx":"rb");
    require(f!=NULL,"cannot open weights/checkpoint");
    if (!raw) {
        Run actual=run;
        file_io(f,&actual,sizeof(actual),save);
        require(!memcmp(&actual,&run,sizeof(run)),"checkpoint configuration or data differs");
        file_io(f,&step,sizeof(step),save);
        require(step>=0 && step<=run.steps,"invalid step");
    }
    array_io(f,m->w,m->weights,save);
    array_io(f,m->bn,m->buffers,save);
    if (!raw) { array_io(f,m->m,m->weights,save); array_io(f,m->v,m->weights,save); }
    require(save || fgetc(f)==EOF,"unexpected trailing bytes");
    require(!fclose(f),"file close failed");
    if (save) require(!rename(tmp,path),"checkpoint rename failed");
    return step;
}
static void dump_tensor(FILE *f, Node *o) {
    size_t n=count(o);
    real *a=(real *)malloc(n*sizeof(real));
    float *b=(float *)malloc(n*sizeof(float));
    require(a && b,"trace allocation failed");
    download(a,o->x,n*sizeof(real));
    for (size_t i=0;i<n;i++) b[i]=(float)a[i];
    file_io(f,b,n*sizeof(float),1); free(a); free(b);
}
static void trace(Model *m, const char *path, int training) {
    FILE *f=fopen(path,"wbx");
    require(f!=NULL,"cannot create parity trace");
    dump_tensor(f,m->pixels); dump_tensor(f,m->actions);
    array_io(f,m->dirs,(size_t)m->s.d*m->s.dirs,1);
    dump_tensor(f,m->z); dump_tensor(f,m->pred);
    array_io(f,m->metrics,3,1);
    if (training) {
        // Seeds let the PyTorch oracle replay the same four masks per predictor block.
        unsigned rng;
        download(&rng,m->rng,sizeof(rng));
        for (int i=0;i<m->n;i++) if (m->nodes[i].drop) {
            uint32_t salt=rng^mix((uint32_t)i+1);
            file_io(f,&salt,sizeof(salt),1);
        }
        array_io(f,m->dw,m->weights,1);
    }
    require(!fclose(f),"trace close failed");
}
static int number(const char *s, int lo, int hi) {
    char *end=NULL;
    long v=strtol(s,&end,10);
    require(s!=end && !*end && v>=lo && v<=hi,"invalid integer option");
    return (int)v;
}
static float decimal_option(const char *s, float lo, float hi) {
    char *end=NULL;
    float v=strtof(s,&end);
    require(s!=end && !*end && v>=lo && v<=hi,"invalid decimal option");
    return v;
}
static void help(void) {
    puts("train --data push.bin [--model lewm|clean|tiny] [--batch B] [--steps N]\n"
         "      [--seed S] [--lr LR] [--dropout P] [--warmup N] [--log N] [--val N]\n"
         "      [--stop STEP] [--save FILE] [--resume FILE | --load FLOATS] [--export FLOATS]\n"
         "      [--eval] [--trace FILE] [--plan] [--side N --patch N --width N --heads N --depth N]\n"
         "Defaults: lewm, batch 4, steps 10, lr 5e-5, dropout 0.1, seed 3072.\n"
         "--warmup excludes initial updates from timing. --stop preserves the full LR schedule.");
}
int main(int argc, char **argv) {
    int batch=4, steps=10, stop=0, warmup=0, log_interval=10, val=1, eval=0, plan=0;
    int side=0, patch=0, width=0, depth=0, heads=0;
    unsigned seed=3072;
    float lr=5e-5f, dropout=.1f;
    const char *path=NULL, *save=NULL, *resume=NULL, *load=NULL, *dump=NULL, *out=NULL;
    Shape s=clean; s.published=1;
    for (int i=1;i<argc;i++) {
        const char *flag=argv[i];
        if (!strcmp(flag,"--help")) { help(); return 0; }
        if (!strcmp(flag,"--eval")) { eval=1; continue; }
        if (!strcmp(flag,"--plan")) { plan=1; continue; }
        require(++i<argc,"missing option value");
        const char *v=argv[i];
        if (!strcmp(flag,"--data")) path=v;
        else if (!strcmp(flag,"--save")) save=v;
        else if (!strcmp(flag,"--resume")) resume=v;
        else if (!strcmp(flag,"--load")) load=v;
        else if (!strcmp(flag,"--trace")) dump=v;
        else if (!strcmp(flag,"--export")) out=v;
        else if (!strcmp(flag,"--model")) {
            if (!strcmp(v,"tiny")) s=tiny;
            else { require(!strcmp(v,"lewm") || !strcmp(v,"clean"),"unknown model");
                   s=clean; s.published=!strcmp(v,"lewm"); }
        }
        else if (!strcmp(flag,"--batch")) batch=number(v,1,4096);
        else if (!strcmp(flag,"--steps")) steps=number(v,1,1000000000);
        else if (!strcmp(flag,"--stop")) stop=number(v,1,1000000000);
        else if (!strcmp(flag,"--warmup")) warmup=number(v,0,1000000000);
        else if (!strcmp(flag,"--log")) log_interval=number(v,1,1000000000);
        else if (!strcmp(flag,"--val")) val=number(v,0,1000000);
        else if (!strcmp(flag,"--seed")) seed=(unsigned)number(v,0,INT_MAX);
        else if (!strcmp(flag,"--lr")) lr=decimal_option(v,0,1);
        else if (!strcmp(flag,"--dropout")) dropout=decimal_option(v,0,.99f);
        else if (!strcmp(flag,"--side")) side=number(v,1,1024);
        else if (!strcmp(flag,"--patch")) patch=number(v,1,256);
        else if (!strcmp(flag,"--width")) width=number(v,1,16384);
        else if (!strcmp(flag,"--depth")) depth=number(v,1,256);
        else if (!strcmp(flag,"--heads")) heads=number(v,1,256);
        else { help(); return 1; }
    }
    if (side) s.side=side;
    if (patch) s.patch=patch;
    if (width) s.d=width;
    if (depth) s.depth=depth;
    if (heads) s.heads=heads;
    require(!(s.side%s.patch) && !(s.d%s.heads) && s.side/s.patch<=32,"invalid grid or heads");
    int n=1+(s.side/s.patch)*(s.side/s.patch);
    require(plan || ((size_t)batch*F*n*4*s.d<=INT_MAX && (size_t)batch*F*3*s.side*s.side<=INT_MAX),
            "single-device activation exceeds indexing limit");
    require(!resume || !load,"choose either --resume or --load");
    if (!stop) stop=steps;
    require(stop<=steps && (eval?val>0:warmup<stop),"invalid stop, validation or timing warmup");
    setvbuf(stdout,NULL,_IOLBF,0);
    Model *m=(Model *)calloc(1,sizeof(Model));
    require(m!=NULL,"model allocation failed");
    build(m,s,batch);
    m->dropout=dropout;
    printf("backend=%s bytes_per_activation=%zu parameters=%zu batch=%d side=%d patch=%d "
           "tokens=%d depth=%d width=%d seed=%u weights_grad_adam_GB=%.4f activation_GB=%.4f\n",
           backend,sizeof(real),m->weights,batch,s.side,s.patch,n,s.depth,s.d,seed,
           16e-9*m->weights,1e-9*sizeof(real)*(m->activations+m->gradients+m->scratch));
    if (plan) { free(m); return 0; }
    require(path!=NULL,"--data is required");
    require((!dump || strcmp(dump,path)) && (!out || strcmp(out,path)) && (!save || strcmp(save,path)),
            "an output path matches the input data");
    Data data=dataset(path);
    Run run={"LEWM001",s,batch,steps,seed,lr,dropout,{0}};
    memcpy(run.identity,data.map+40,32);
    printf("source=%u train_windows=%u val_windows=%u id=",data.size,data.nt,data.nv);
    for (int j=0;j<32;j++) printf("%02x",run.identity[j]);
    puts("");
    init_model(m,data.size,seed);
    int first=0;
    if (resume || load) first=checkpoint(m,resume?resume:load,run,0,0,load!=NULL);
    require(eval || first+warmup<stop,"no timed steps");
    size_t frame=3*(size_t)data.size*data.size, rgb_bytes=batch*F*frame;
    size_t action_bytes=(size_t)batch*T*A*sizeof(float);
    uint8_t *rgb=(uint8_t *)malloc(rgb_bytes);
    float *actions=(float *)malloc(action_bytes);
    require(rgb && actions,"batch allocation failed");
    int nw=steps/20>0?steps/20:1;
    double start=0, validation=0;
    int train_end=eval?first:stop;
    for (int i=first;i<train_end+val;i++) {
        int train=i<train_end, step=train?i:i-train_end;
        if (train && i==first+warmup) { sync_device(); start=seconds(); }
        uint32_t key=mix(seed^mix((uint32_t)step)^(train?0x91ce7u:0xbeefu));
        unsigned rng=mix(key^0x7160ab1u);
        for (int j=0;j<batch;j++) {
            uint32_t ix=mix(key+j), row=train?data.train[ix%data.nt]:data.val[ix%data.nv];
            require(row<=data.rows-F*SKIP,"window outside dataset");
            for (int t=0;t<F;t++)
                memcpy(rgb+(j*F+t)*frame,data.pixels+(row+t*SKIP)*frame,frame);
            memcpy(actions+(size_t)j*T*A,data.actions+2*(size_t)row,T*A*sizeof(float));
        }
        upload(m->rgb,rgb,rgb_bytes); upload(m->act,actions,action_bytes);
        upload(m->rng,&rng,sizeof(rng));
        compute(m,train);

        if (train) {
            float mult=step<nw?(float)(step+1)/nw:
                .5f*(1.f+cosf(3.14159265359f*(step-nw)/(steps-nw)));
            update(m,step,lr*mult);
        }
        int last=train && i+1==train_end;
        if (!train || last || (i+1)%log_interval==0 || i==first) {
            float stats[3];
            download(stats,m->metrics,sizeof(stats));
            require(isfinite(stats[0]+stats[1]+stats[2]),"nonfinite loss or gradient");
            if (train) printf("step=%d mse=%.9g sigreg=%.9g loss=%.9g grad_norm=%.9g\n",
                              i+1,stats[0],stats[1],stats[0]+.09*stats[1],stats[2]);
            else validation+=stats[0];
        }
        if (last) {
            sync_device();
            double elapsed=seconds()-start;
            int timed=train_end-first-warmup;
            printf("timed_steps=%d seconds=%.6f ms/step=%.4f windows/s=%.2f frames/s=%.2f\n",
                   timed,elapsed,elapsed*1000/timed,(double)timed*batch/elapsed,(double)timed*batch*F/elapsed);
        }
        if (dump && (last || (eval && !step))) trace(m,dump,train);
    }
    if (val) printf("validation_batches=%d val_mse=%.9g\n",val,validation/val);
    if (save) checkpoint(m,save,run,train_end,1,0);
    if (out) checkpoint(m,out,run,train_end,1,1);
    free(rgb); free(actions); munmap((void *)data.map,data.bytes); cleanup(m); free(m);
    return 0;
}
