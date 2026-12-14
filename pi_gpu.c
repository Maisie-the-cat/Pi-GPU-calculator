/*
 * pi_gpu.c - Chudnovsky pi calculator with optional OpenCL leaf offload.
 * Copyright (C) 2026 Samuel Thornhill
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Heavy multi-precision merge: CPU, GMP + OpenMP binary splitting.
 * Optional OpenCL (--gpu) only evaluates leaf terms exactly in
 * 256-bit sign-magnitude arithmetic; experimental, not claimed
 * faster than CPU leaves. Default CPU path is the verified reference.
 * Build: make   Run: ./pi_gpu --digits 10000
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <gmp.h>
#include <omp.h>
#ifdef HAVE_OPENCL
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#endif

#define CHD_A 13591409LL
#define CHD_B 545140134LL
#define CHD_C3_OVER_24 10939058860032000ULL
#define DIGITS_PER_TERM 14.181647462725477
#define GUARD_DIGITS 20
#define MAX_DIGITS_CAP 500000000LL
#define DEFAULT_CHUNK_TERMS 65536LL
#define GPU_BATCH_TERMS 65536
#define LEAF_LIMBS 8
#define SERIAL_CUTOFF 256

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void *xmalloc(size_t n) {
    if (n == 0) n = 1;
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "error: out of memory allocating %zu bytes\n", n); exit(EXIT_FAILURE); }
    return p;
}

typedef struct {
    int64_t digits, chunk_terms;
    int threads;
    double mem_fraction;
    const char *output, *checkpoint;
    bool resume, force, use_gpu, gpu_required, quiet;
} options_t;

static void usage(FILE *out) {
    fprintf(out,
        "Usage: pi_gpu [options]\n"
        "  --digits N          decimal digits (default: auto-size from RAM)\n"
        "  --threads N         OpenMP threads\n"
        "  --output PATH       output file (default pi_<digits>_digits.txt)\n"
        "  --force             overwrite output; exceed memory model\n"
        "  --gpu               try OpenCL leaf evaluation (experimental)\n"
        "  --gpu-required      fail if OpenCL unavailable/fails\n"
        "  --chunk-terms N     terms per chunk (progress/checkpoint)\n"
        "  --mem-fraction F    RAM fraction for auto-sizing (0<F<=0.9)\n"
        "  --checkpoint PATH   resumable checkpoint after each chunk\n"
        "  --resume            resume from --checkpoint\n"
        "  --quiet             suppress progress\n"
        "  --help              this help\n");
}
static int parse_i64(const char *s, int64_t *out) {
    char *end = NULL; errno = 0;
    long long v = strtoll(s, &end, 10);
    if (errno || !end || *end || end == s) return -1;
    *out = (int64_t)v; return 0;
}
static int parse_options(int argc, char **argv, options_t *o) {
    memset(o, 0, sizeof(*o));
    o->chunk_terms = DEFAULT_CHUNK_TERMS; o->mem_fraction = 0.40;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *next = i + 1 < argc ? argv[i+1] : NULL;
        if (!strcmp(a,"--help") || !strcmp(a,"-h")) { usage(stdout); exit(0); }
        else if (!strcmp(a,"--force")) o->force = true;
        else if (!strcmp(a,"--gpu")) o->use_gpu = true;
        else if (!strcmp(a,"--gpu-required")) { o->use_gpu = true; o->gpu_required = true; }
        else if (!strcmp(a,"--resume")) o->resume = true;
        else if (!strcmp(a,"--quiet")) o->quiet = true;
        else if (!strcmp(a,"--digits") && next) { if (parse_i64(next,&o->digits)) goto bad; i++; }
        else if (!strcmp(a,"--chunk-terms") && next) { if (parse_i64(next,&o->chunk_terms)) goto bad; i++; }
        else if (!strcmp(a,"--threads") && next) {
            int64_t v; if (parse_i64(next,&v) || v<1 || v>1024) goto bad; o->threads=(int)v; i++;
        } else if (!strcmp(a,"--mem-fraction") && next) {
            char *end=NULL; o->mem_fraction=strtod(next,&end); if (!end||*end) goto bad; i++;
        }
        else if (!strcmp(a,"--output") && next) { o->output=next; i++; }
        else if (!strcmp(a,"--checkpoint") && next) { o->checkpoint=next; i++; }
        else goto bad;
    }
    if (o->digits<0 || o->digits>MAX_DIGITS_CAP) goto bad;
    if (o->chunk_terms<1 || o->chunk_terms>100000000LL) goto bad;
    if (!(o->mem_fraction>0.0 && o->mem_fraction<=0.9)) goto bad;
    if (o->resume && !o->checkpoint) goto bad;
    return 0;
bad:
    fprintf(stderr,"error: invalid arguments\n"); usage(stderr); return -1;
}

static uint64_t available_memory_bytes(void) {
    FILE *f = fopen("/proc/meminfo","r");
    if (!f) return 0;
    char line[512]; uint64_t result = 0;
    while (fgets(line,sizeof(line),f)) {
        if (strncmp(line,"MemAvailable:",13)==0) {
            unsigned long long kb=0;
            if (sscanf(line+13,"%llu",&kb)==1 && kb>0) result=(uint64_t)kb*1024ULL;
            break;
        }
    }
    fclose(f); return result;
}
/* Conservative peak model; see README. Explicit digits above it need --force. */
#define BYTES_PER_DIGIT_MODEL 48.0
#define MEM_RESERVE_BYTES (512ULL*1024*1024)
static int64_t auto_digits(uint64_t avail, double fraction) {
    if (avail <= MEM_RESERVE_BYTES) return 1000;
    double budget = (double)(avail-MEM_RESERVE_BYTES)*fraction;
    int64_t d = (int64_t)(budget/BYTES_PER_DIGIT_MODEL);
    if (d<1000) d=1000;
    if (d>MAX_DIGITS_CAP) d=MAX_DIGITS_CAP;
    return d - d%100;
}

static void leaf_cpu(int64_t k, mpz_t P, mpz_t Q, mpz_t T) {
    if (k==0) { mpz_set_ui(P,1); mpz_set_ui(Q,1); mpz_set_si(T,CHD_A); return; }
    mpz_set_si(P,6*k-5); mpz_mul_si(P,P,6*k-1); mpz_mul_si(P,P,2*k-1);
    mpz_set_si(Q,k); mpz_mul_si(Q,Q,k); mpz_mul_si(Q,Q,k);
    mpz_mul_ui(Q,Q,(unsigned long)CHD_C3_OVER_24);
    mpz_set_si(T,CHD_B); mpz_mul_si(T,T,k); mpz_add_ui(T,T,(unsigned long)CHD_A);
    mpz_mul(T,T,P);
    if (k&1) mpz_neg(T,T);
}
static void bs_cpu(int64_t a,int64_t b,mpz_t P,mpz_t Q,mpz_t T,int depth) {
    if (b-a==1) { leaf_cpu(a,P,Q,T); return; }
    int64_t m=a+(b-a)/2;
    mpz_t PL,QL,TL,PR,QR,TR;
    mpz_init(PL);mpz_init(QL);mpz_init(TL);mpz_init(PR);mpz_init(QR);mpz_init(TR);
    bool parallel = (b-a>SERIAL_CUTOFF && depth<6);
    #pragma omp task shared(PL,QL,TL) if(parallel)
    bs_cpu(a,m,PL,QL,TL,depth+1);
    #pragma omp task shared(PR,QR,TR) if(parallel)
    bs_cpu(m,b,PR,QR,TR,depth+1);
    #pragma omp taskwait
    mpz_mul(P,PL,PR); mpz_mul(Q,QL,QR);
    mpz_mul(TL,TL,QR); mpz_mul(PL,PL,TR); mpz_add(T,TL,PL);
    mpz_clear(PL);mpz_clear(QL);mpz_clear(TL);mpz_clear(PR);mpz_clear(QR);mpz_clear(TR);
}
static void merge_into(mpz_t P,mpz_t Q,mpz_t T,const mpz_t P2,const mpz_t Q2,const mpz_t T2) {
    mpz_t tmp; mpz_init(tmp);
    mpz_mul(T,T,Q2); mpz_mul(tmp,P,T2); mpz_add(T,T,tmp);
    mpz_mul(P,P,P2); mpz_mul(Q,Q,Q2); mpz_clear(tmp);
}

#ifdef HAVE_OPENCL
static const char *kernel_source =
"#define NL 8\n"
"static void mul_u32(__private uint *a, uint m) {\n"
" ulong carry=0;\n"
" for(int i=0;i<NL;i++){ulong cur=(ulong)a[i]*(ulong)m+carry;a[i]=(uint)cur;carry=cur>>32;}}\n"
"static void mul_u64(__private uint *a, ulong m) {\n"
" uint orig[NL]; for(int i=0;i<NL;i++) orig[i]=a[i];\n"
" mul_u32(a,(uint)m);\n"
" uint hi[NL]; for(int i=0;i<NL;i++) hi[i]=orig[i];\n"
" mul_u32(hi,(uint)(m>>32));\n"
" ulong carry=0;\n"
" for(int i=1;i<NL;i++){ulong cur=(ulong)a[i]+(ulong)hi[i-1]+carry;a[i]=(uint)cur;carry=cur>>32;}}\n"
"__kernel void eval_leaf_terms(const long first_k,const int num_terms,\n"
" __global uint *p_out,__global uint *q_out,__global uint *t_out,__global int *sign_out){\n"
" int tid=get_global_id(0); if(tid>=num_terms) return;\n"
" long k=first_k+tid;\n"
" uint P[NL]={0}; uint Q[NL]={0}; uint T[NL]={0};\n"
" int sp=1,st=1;\n"
" if(k==0){P[0]=1;Q[0]=1;T[0]=13591409u;}\n"
" else{\n"
"  long f1=6*k-5,f2=6*k-1,f3=2*k-1; P[0]=1;\n"
"  if(f1<0){sp=-sp;f1=-f1;} if(f2<0){sp=-sp;f2=-f2;} if(f3<0){sp=-sp;f3=-f3;}\n"
"  mul_u32(P,(uint)f1);mul_u32(P,(uint)f2);mul_u32(P,(uint)f3);\n"
"  ulong c3=10939058860032000UL; Q[0]=(uint)c3; Q[1]=(uint)(c3>>32);\n"
"  mul_u32(Q,(uint)k);mul_u32(Q,(uint)k);mul_u32(Q,(uint)k);\n"
"  for(int i=0;i<NL;i++) T[i]=P[i];\n"
"  mul_u64(T,13591409UL+545140134UL*(ulong)k);\n"
"  st=sp*((k&1)?-1:1);\n"
" }\n"
" int base=tid*NL;\n"
" for(int i=0;i<NL;i++){p_out[base+i]=P[i];q_out[base+i]=Q[i];t_out[base+i]=T[i];}\n"
" sign_out[tid*2]=sp; sign_out[tid*2+1]=st;\n"
"}\n";

typedef struct {
    cl_context context; cl_command_queue queue; cl_program program; cl_kernel kernel;
    cl_mem buf_p,buf_q,buf_t,buf_sign;
    char device_name[256]; cl_device_type device_type;
} gpu_ctx_t;

static void gpu_cleanup(gpu_ctx_t *g) {
    if(g->buf_p)clReleaseMemObject(g->buf_p);
    if(g->buf_q)clReleaseMemObject(g->buf_q);
    if(g->buf_t)clReleaseMemObject(g->buf_t);
    if(g->buf_sign)clReleaseMemObject(g->buf_sign);
    if(g->kernel)clReleaseKernel(g->kernel);
    if(g->program)clReleaseProgram(g->program);
    if(g->queue)clReleaseCommandQueue(g->queue);
    if(g->context)clReleaseContext(g->context);
    memset(g,0,sizeof(*g));
}
static int gpu_init(gpu_ctx_t *g) {
    memset(g,0,sizeof(*g));
    cl_uint nplat=0;
    if(clGetPlatformIDs(0,NULL,&nplat)!=CL_SUCCESS||nplat==0) return -1;
    cl_platform_id *plats=xmalloc(nplat*sizeof(*plats));
    if(clGetPlatformIDs(nplat,plats,NULL)!=CL_SUCCESS){free(plats);return -1;}
    cl_device_id device=NULL;
    cl_device_type wanted[2]={CL_DEVICE_TYPE_GPU,CL_DEVICE_TYPE_CPU};
    for(int w=0;w<2&&!device;w++)
        for(cl_uint i=0;i<nplat&&!device;i++){
            cl_device_id dev=NULL;
            if(clGetDeviceIDs(plats[i],wanted[w],1,&dev,NULL)==CL_SUCCESS){
                device=dev; g->device_type=wanted[w];
            }
        }
    free(plats);
    if(!device) return -1;
    if(clGetDeviceInfo(device,CL_DEVICE_NAME,sizeof(g->device_name),g->device_name,NULL)!=CL_SUCCESS)
        snprintf(g->device_name,sizeof(g->device_name),"(unknown)");
    cl_int err=CL_SUCCESS;
    g->context=clCreateContext(NULL,1,&device,NULL,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    g->queue=clCreateCommandQueueWithProperties(g->context,device,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    g->program=clCreateProgramWithSource(g->context,1,&kernel_source,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    err=clBuildProgram(g->program,1,&device,NULL,NULL,NULL);
    if(err!=CL_SUCCESS){
        size_t log_size=0;
        clGetProgramBuildInfo(g->program,device,CL_PROGRAM_BUILD_LOG,0,NULL,&log_size);
        if(log_size>1){
            char *log=xmalloc(log_size);
            clGetProgramBuildInfo(g->program,device,CL_PROGRAM_BUILD_LOG,log_size,log,NULL);
            fprintf(stderr,"OpenCL kernel build log:\n%s\n",log); free(log);
        }
        goto fail;
    }
    g->kernel=clCreateKernel(g->program,"eval_leaf_terms",&err);
    if(err!=CL_SUCCESS) goto fail;
    size_t limb_bytes=(size_t)GPU_BATCH_TERMS*LEAF_LIMBS*sizeof(cl_uint);
    g->buf_p=clCreateBuffer(g->context,CL_MEM_WRITE_ONLY,limb_bytes,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    g->buf_q=clCreateBuffer(g->context,CL_MEM_WRITE_ONLY,limb_bytes,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    g->buf_t=clCreateBuffer(g->context,CL_MEM_WRITE_ONLY,limb_bytes,NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    g->buf_sign=clCreateBuffer(g->context,CL_MEM_WRITE_ONLY,
        (size_t)GPU_BATCH_TERMS*2*sizeof(cl_int),NULL,&err);
    if(err!=CL_SUCCESS) goto fail;
    return 0;
fail:
    gpu_cleanup(g); return -1;
}
static int gpu_range(gpu_ctx_t *g,int64_t a,int64_t b,mpz_t P,mpz_t Q,mpz_t T) {
    int64_t total=b-a;
    if(total<1) return -1;
    mpz_t *mp=calloc((size_t)total,sizeof(mpz_t));
    mpz_t *mq=calloc((size_t)total,sizeof(mpz_t));
    mpz_t *mt=calloc((size_t)total,sizeof(mpz_t));
    if(!mp||!mq||!mt){free(mp);free(mq);free(mt);return -1;}
    for(int64_t i=0;i<total;i++){mpz_init(mp[i]);mpz_init(mq[i]);mpz_init(mt[i]);}
    uint32_t *hp=xmalloc((size_t)GPU_BATCH_TERMS*LEAF_LIMBS*4);
    uint32_t *hq=xmalloc((size_t)GPU_BATCH_TERMS*LEAF_LIMBS*4);
    uint32_t *ht=xmalloc((size_t)GPU_BATCH_TERMS*LEAF_LIMBS*4);
    int32_t *hs=xmalloc((size_t)GPU_BATCH_TERMS*2*4);
    int rc=-1;
    for(int64_t start=a;start<b;start+=GPU_BATCH_TERMS){
        int64_t remain=b-start;
        cl_int n=(cl_int)(remain<GPU_BATCH_TERMS?remain:GPU_BATCH_TERMS);
        cl_long first_k=(cl_long)start; cl_int err;
        err=clSetKernelArg(g->kernel,0,sizeof(first_k),&first_k);
        if(err==CL_SUCCESS)err=clSetKernelArg(g->kernel,1,sizeof(n),&n);
        if(err==CL_SUCCESS)err=clSetKernelArg(g->kernel,2,sizeof(cl_mem),&g->buf_p);
        if(err==CL_SUCCESS)err=clSetKernelArg(g->kernel,3,sizeof(cl_mem),&g->buf_q);
        if(err==CL_SUCCESS)err=clSetKernelArg(g->kernel,4,sizeof(cl_mem),&g->buf_t);
        if(err==CL_SUCCESS)err=clSetKernelArg(g->kernel,5,sizeof(cl_mem),&g->buf_sign);
        size_t global=(size_t)n;
        if(err==CL_SUCCESS)err=clEnqueueNDRangeKernel(g->queue,g->kernel,1,NULL,&global,NULL,0,NULL,NULL);
        size_t limb_bytes=(size_t)n*LEAF_LIMBS*4;
        if(err==CL_SUCCESS)err=clEnqueueReadBuffer(g->queue,g->buf_p,CL_TRUE,0,limb_bytes,hp,0,NULL,NULL);
        if(err==CL_SUCCESS)err=clEnqueueReadBuffer(g->queue,g->buf_q,CL_TRUE,0,limb_bytes,hq,0,NULL,NULL);
        if(err==CL_SUCCESS)err=clEnqueueReadBuffer(g->queue,g->buf_t,CL_TRUE,0,limb_bytes,ht,0,NULL,NULL);
        if(err==CL_SUCCESS)err=clEnqueueReadBuffer(g->queue,g->buf_sign,CL_TRUE,0,(size_t)n*2*4,hs,0,NULL,NULL);
        if(err!=CL_SUCCESS){fprintf(stderr,"error: OpenCL leaf evaluation failed (%d)\n",err);goto done;}
        for(cl_int i=0;i<n;i++){
            int64_t idx=(start-a)+i;
            mpz_import(mp[idx],LEAF_LIMBS,-1,4,0,0,hp+(size_t)i*LEAF_LIMBS);
            mpz_import(mq[idx],LEAF_LIMBS,-1,4,0,0,hq+(size_t)i*LEAF_LIMBS);
            mpz_import(mt[idx],LEAF_LIMBS,-1,4,0,0,ht+(size_t)i*LEAF_LIMBS);
            if(hs[i*2]<0)mpz_neg(mp[idx],mp[idx]);
            if(hs[i*2+1]<0)mpz_neg(mt[idx],mt[idx]);
        }
    }
    for(int64_t n=total;n>1;n=(n+1)/2){
        int64_t pairs=n/2;
        #pragma omp parallel for schedule(dynamic,1)
        for(int64_t i=0;i<pairs;i++)
            merge_into(mp[2*i],mq[2*i],mt[2*i],mp[2*i+1],mq[2*i+1],mt[2*i+1]);
        for(int64_t i=0;i<pairs;i++){
            mpz_swap(mp[i],mp[2*i]);mpz_swap(mq[i],mq[2*i]);mpz_swap(mt[i],mt[2*i]);
        }
        if(n&1){mpz_swap(mp[pairs],mp[n-1]);mpz_swap(mq[pairs],mq[n-1]);mpz_swap(mt[pairs],mt[n-1]);}
    }
    mpz_set(P,mp[0]);mpz_set(Q,mq[0]);mpz_set(T,mt[0]); rc=0;
done:
    for(int64_t i=0;i<total;i++){mpz_clear(mp[i]);mpz_clear(mq[i]);mpz_clear(mt[i]);}
    free(mp);free(mq);free(mt);free(hp);free(hq);free(ht);free(hs);
    return rc;
}
#endif

static int checkpoint_save(const char *path,int64_t digits,int64_t nterms,
                           int64_t next_k,mpz_t P,mpz_t Q,mpz_t T) {
    char *tmp=NULL;
    if(asprintf(&tmp,"%s.tmp",path)<0) return -1;
    FILE *f=fopen(tmp,"wb");
    if(!f){free(tmp);return -1;}
    int rc=-1; int64_t hdr[3]={digits,nterms,next_k};
    if(fwrite("PIGPUCK1",1,8,f)!=8) goto done;
    if(fwrite(hdr,sizeof(hdr),1,f)!=1) goto done;
    if(mpz_out_raw(f,P)==0) goto done;
    if(mpz_out_raw(f,Q)==0) goto done;
    if(mpz_out_raw(f,T)==0) goto done;
    if(fflush(f)!=0) goto done;
    if(fclose(f)!=0){f=NULL;goto done;}
    f=NULL;
    if(rename(tmp,path)!=0) goto done;
    rc=0;
done:
    if(f)fclose(f);
    if(rc!=0)unlink(tmp);
    free(tmp); return rc;
}
static int checkpoint_load(const char *path,int64_t digits,int64_t nterms,
                           int64_t *next_k,mpz_t P,mpz_t Q,mpz_t T) {
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    char magic[8]; int64_t hdr[3]; int rc=-1;
    if(fread(magic,1,8,f)!=8||memcmp(magic,"PIGPUCK1",8)) goto done;
    if(fread(hdr,sizeof(hdr),1,f)!=1) goto done;
    if(hdr[0]!=digits||hdr[1]!=nterms||hdr[2]<0||hdr[2]>nterms) goto done;
    if(mpz_inp_raw(P,f)==0) goto done;
    if(mpz_inp_raw(Q,f)==0) goto done;
    if(mpz_inp_raw(T,f)==0) goto done;
    *next_k=hdr[2]; rc=0;
done:
    fclose(f); return rc;
}

int main(int argc,char **argv) {
    options_t opt;
    if(parse_options(argc,argv,&opt)!=0) return EXIT_FAILURE;
    if(opt.threads>0) omp_set_num_threads(opt.threads);
    signal(SIGINT,on_signal); signal(SIGTERM,on_signal);
    uint64_t avail=available_memory_bytes();
    int64_t digits=opt.digits;
    if(digits==0){
        digits=auto_digits(avail,opt.mem_fraction);
        if(!opt.quiet)printf("Auto-sized from available RAM: %"PRId64" digits\n",digits);
    } else if(avail>MEM_RESERVE_BYTES && !opt.force){
        double model=(double)digits*BYTES_PER_DIGIT_MODEL;
        double budget=(double)(avail-MEM_RESERVE_BYTES)*opt.mem_fraction;
        if(model>budget){
            fprintf(stderr,"error: %"PRId64" digits exceeds conservative memory model "
                "(%.1f GB vs %.1f GB budget); use --force\n",digits,model/1e9,budget/1e9);
            return EXIT_FAILURE;
        }
    }
    if(digits<1)digits=1;
    int64_t nterms=(int64_t)ceil((double)(digits+GUARD_DIGITS)/DIGITS_PER_TERM)+1;
    char default_output[128];
    const char *output=opt.output;
    if(!output){
        snprintf(default_output,sizeof(default_output),"pi_%"PRId64"_digits.txt",digits);
        output=default_output;
    }
    if(!opt.quiet){
        printf("Pi calculator: %"PRId64" digits, %"PRId64" terms, %d threads\n",
               digits,nterms,omp_get_max_threads());
        if(avail)printf("Available RAM: %.1f GB\n",(double)avail/1e9);
    }
#ifdef HAVE_OPENCL
    gpu_ctx_t gpu; bool gpu_ok=false;
    if(opt.use_gpu){
        if(gpu_init(&gpu)==0){
            gpu_ok=true;
            if(!opt.quiet)printf("OpenCL device: %s (%s) - experimental leaf offload\n",
                gpu.device_name,
                gpu.device_type==CL_DEVICE_TYPE_GPU?"GPU":"CPU - not GPU acceleration");
        } else if(opt.gpu_required){
            fprintf(stderr,"error: --gpu-required but no working OpenCL device/kernel\n");
            return EXIT_FAILURE;
        } else fprintf(stderr,"warning: OpenCL unavailable, using CPU path\n");
    }
#else
    if(opt.gpu_required){fprintf(stderr,"error: built without OpenCL\n");return EXIT_FAILURE;}
    if(opt.use_gpu&&!opt.quiet)printf("Built without OpenCL; using CPU path\n");
#endif
    mpz_t P,Q,T; mpz_init(P);mpz_init(Q);mpz_init(T);
    int64_t next_k=0; bool have_acc=false;
    if(opt.resume){
        if(checkpoint_load(opt.checkpoint,digits,nterms,&next_k,P,Q,T)!=0){
            fprintf(stderr,"error: cannot resume from %s\n",opt.checkpoint);
            return EXIT_FAILURE;
        }
        have_acc=next_k>0;
        if(!opt.quiet)printf("Resumed at term %"PRId64"/%"PRId64"\n",next_k,nterms);
    }
    double t0=now_sec();
    while(next_k<nterms){
        if(g_stop){
            fprintf(stderr,"\nInterrupted at term %"PRId64"/%"PRId64"%s\n",next_k,nterms,
                opt.checkpoint?"; checkpoint saved, rerun with --resume":"");
            if(opt.checkpoint&&have_acc)
                checkpoint_save(opt.checkpoint,digits,nterms,next_k,P,Q,T);
            return 130;
        }
        int64_t end=next_k+opt.chunk_terms;
        if(end>nterms)end=nterms;
        mpz_t CP,CQ,CT; mpz_init(CP);mpz_init(CQ);mpz_init(CT);
        int rc=-1;
#ifdef HAVE_OPENCL
        if(gpu_ok)rc=gpu_range(&gpu,next_k,end,CP,CQ,CT);
        if(rc!=0&&opt.gpu_required){
            fprintf(stderr,"error: OpenCL leaf evaluation failed\n");
            return EXIT_FAILURE;
        }
        if(rc!=0&&gpu_ok){
            fprintf(stderr,"warning: OpenCL failed, falling back to CPU\n");
            gpu_cleanup(&gpu); gpu_ok=false;
        }
#endif
        if(rc!=0){
            #pragma omp parallel
            #pragma omp single
            bs_cpu(next_k,end,CP,CQ,CT,0);
        }
        if(!have_acc){mpz_set(P,CP);mpz_set(Q,CQ);mpz_set(T,CT);have_acc=true;}
        else merge_into(P,Q,T,CP,CQ,CT);
        mpz_clear(CP);mpz_clear(CQ);mpz_clear(CT);
        next_k=end;
        if(opt.checkpoint&&
           checkpoint_save(opt.checkpoint,digits,nterms,next_k,P,Q,T)!=0)
            fprintf(stderr,"warning: checkpoint save failed: %s\n",strerror(errno));
        if(!opt.quiet){
            printf("\rTerms %"PRId64"/%"PRId64" (%.1f%%)  %.1fs",next_k,nterms,
                   100.0*(double)next_k/(double)nterms,now_sec()-t0);
            fflush(stdout);
        }
    }
    double t_bs=now_sec();
    if(!opt.quiet)printf("\nBinary splitting: %.3f s\n",t_bs-t0);
    mpz_t pow10,sqrt_val,num,den,pi_val;
    mpz_init(pow10);mpz_init(sqrt_val);mpz_init(num);mpz_init(den);mpz_init(pi_val);
    mpz_ui_pow_ui(pow10,10,(unsigned long)(digits+GUARD_DIGITS));
    mpz_mul_ui(sqrt_val,pow10,10005);
    mpz_mul(sqrt_val,sqrt_val,pow10);
    mpz_sqrt(sqrt_val,sqrt_val);
    mpz_mul(num,Q,sqrt_val); mpz_mul_ui(num,num,426880);
    /* Range includes k=0 (T=A there), so T/Q already contains the
       A term: denominator is T, not A*Q+T (that form is for k>=1). */
    mpz_set(den,T);
    mpz_fdiv_q(pi_val,num,den);
    mpz_ui_pow_ui(pow10,10,GUARD_DIGITS);
    mpz_fdiv_q(pi_val,pi_val,pow10);
    double t_asm=now_sec();
    char *digits_str=mpz_get_str(NULL,10,pi_val);
    if(!digits_str){fprintf(stderr,"error: decimal conversion failed\n");return EXIT_FAILURE;}
    size_t len=strlen(digits_str);
    if(len!=(size_t)digits+1||digits_str[0]!='3'){
        fprintf(stderr,"error: internal - expected %"PRId64" digits, got %zu leading %.20s\n",digits,len,digits_str);
        free(digits_str); return EXIT_FAILURE;
    }
    double t_conv=now_sec();
    int out_fd=open(output,O_WRONLY|O_CREAT|(opt.force?O_TRUNC:O_EXCL),0600);
    FILE *fout=out_fd>=0?fdopen(out_fd,"w"):NULL;
    if(!fout){
        if(out_fd>=0)close(out_fd);
        fprintf(stderr,"error: cannot open %s: %s%s\n",output,strerror(errno),
                errno==EEXIST?" (use --force to overwrite)":"");
        free(digits_str); return EXIT_FAILURE;
    }
    int write_err=0;
    if(fputs("3.",fout)==EOF)write_err=1;
    for(int64_t i=0;i<digits&&!write_err;i+=1000){
        int64_t chunk=digits-i<1000?digits-i:1000;
        if(fwrite(digits_str+1+i,1,(size_t)chunk,fout)!=(size_t)chunk)write_err=1;
        else if(fputc('\n',fout)==EOF)write_err=1;
    }
    if(fflush(fout)!=0)write_err=1;
    if(fclose(fout)!=0)write_err=1;
    double t_write=now_sec();
    if(write_err){
        fprintf(stderr,"error: writing %s failed: %s\n",output,strerror(errno));
        free(digits_str); return EXIT_FAILURE;
    }
    if(!opt.quiet){
        printf("Digits: %"PRId64"\nPi: 3.%.50s...\n",digits,digits_str+1);
        printf("Timings: splitting %.3fs, assembly %.3fs, conversion %.3fs, "
               "write %.3fs, total %.3fs\n",
               t_bs-t0,t_asm-t_bs,t_conv-t_asm,t_write-t_conv,t_write-t0);
        printf("Written to %s\n",output);
    }
    free(digits_str);
    mpz_clear(pow10);mpz_clear(sqrt_val);mpz_clear(num);mpz_clear(den);mpz_clear(pi_val);
    mpz_clear(P);mpz_clear(Q);mpz_clear(T);
#ifdef HAVE_OPENCL
    if(gpu_ok)gpu_cleanup(&gpu);
#endif
    return EXIT_SUCCESS;
}
