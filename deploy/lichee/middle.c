/* TH1520: YOLO26 layers 11..21. Each feature has its own quantization scale. */
#include "io.h"
#include "shl_ref.h"

void *csinn_(char *params);
#if defined(IV_PART)
#include "part.h"
#elif defined(SPLIT_SECOND)
static const int inputs[3][4] = {{1,64,80,80}, {1,128,40,40}, {1,256,20,20}};
static const int outputs[2][4] = {{1,128,40,40}, {1,384,20,20}};
int middle_stage(void) { return 17; }
#else
static const int inputs[3][4] = {{1,256,20,20}, {1,128,40,40}, {1,128,80,80}};
#if defined(SPLIT_FIRST)
static const int outputs[2][4] = {{1,128,40,40}, {1,64,80,80}};
int middle_stage(void) { return 11; }
#else
static const int outputs[3][4] = {{1,64,80,80}, {1,128,40,40}, {1,384,20,20}};
#endif
#endif
enum { NIN = sizeof(inputs) / sizeof(inputs[0]), NOUT = sizeof(outputs) / sizeof(outputs[0]) };

struct middle {
    struct csinn_session *sess;
    char *params;
    struct csinn_tensor *input[3], *out;
    int8_t *buf[3];
    float inverse[3];
    int zero[3];
};

static int count(const int dims[4]) {
    return dims[1] * dims[2] * dims[3];
}

static int matches(struct csinn_tensor *t, const int dims[4]) {
    return t->layout == CSINN_LAYOUT_NCHW && t->dim_count == 4 &&
           memcmp(t->dim, dims, 4 * sizeof(int)) == 0 && csinn_tensor_size(t) == count(dims);
}

static int quantized(struct csinn_tensor *t) {
    return t->dtype == CSINN_DTYPE_INT8 && t->quant_channel == 1 && t->qinfo &&
           isfinite(t->qinfo->scale) && t->qinfo->scale > 0 &&
           t->qinfo->zero_point >= -128 && t->qinfo->zero_point <= 127;
}

void middle_close(struct middle *m) {
    if (!m) return;
    if (m->sess) {
        csinn_session_deinit(m->sess);
        csinn_free_session(m->sess);
    }
    for (int i = 0; i < NIN; ++i) {
        if (m->input[i]) csinn_free_tensor(m->input[i]);
        free(m->buf[i]);
    }
    if (m->out) csinn_free_tensor(m->out);
    free(m->params);
    free(m);
}

struct middle *middle_open(const char *path) {
    struct middle *m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    int size = 0;
    m->params = get_binary_from_file(path, &size);
    if (!m->params || size < 4128 + (int)sizeof(struct shl_bm_sections)) goto fail;
    struct shl_bm_sections *s = (struct shl_bm_sections *)(m->params + 4128);
    if (s->graph_offset && (int64_t)s->graph_offset * 4096 < size)
        m->sess = csinn_import_binary_model(m->params);
    else if (!s->graph_offset && s->params_offset > 0 && (int64_t)s->params_offset * 4096 < size)
        m->sess = csinn_(m->params + (int64_t)s->params_offset * 4096);
    if (!m->sess || csinn_get_input_number(m->sess) != NIN || csinn_get_output_number(m->sess) != NOUT)
        goto fail;
    m->out = csinn_alloc_tensor(NULL);
    if (!m->out) goto fail;
    for (int i = 0; i < NIN; ++i) {
        struct csinn_tensor *info = csinn_alloc_tensor(NULL);
        if (!info) goto fail;
        if (csinn_get_input(i, info, m->sess) <= 0 || !matches(info, inputs[i]) || !quantized(info)) {
            fprintf(stderr, "Middle: unexpected input %d\n", i);
            csinn_free_tensor(info);
            goto fail;
        }
        m->inverse[i] = 1.f / info->qinfo->scale;
        m->zero[i] = info->qinfo->zero_point;
        csinn_free_tensor(info);
        struct csinn_tensor *t = m->input[i] = csinn_alloc_tensor(NULL);
        size_t bytes = (count(inputs[i]) + 4095u) & ~4095u;
        if (!t || posix_memalign((void **)&m->buf[i], 4096, bytes)) goto fail;
        memset(m->buf[i], 0, bytes);
        t->dtype = CSINN_DTYPE_INT8;
        t->layout = CSINN_LAYOUT_NCHW;
        t->dim_count = 4;
        memcpy(t->dim, inputs[i], sizeof(inputs[i]));
        t->data = m->buf[i];
    }
    return m;
fail:
    middle_close(m);
    return NULL;
}

/* Return only the time inside SHL. Python separately measures the whole call. */
float middle_run(struct middle *m, const float *a, const float *b, const float *c, float *dest) {
    const float *src[] = {a, b, c};
    for (int i = 0; i < NIN; ++i) {
        const float inv = m->inverse[i];
        const int zero = m->zero[i];
        for (int j = 0; j < count(inputs[i]); ++j) {
            float x = src[i][j] * inv;
            if (!isfinite(x)) return -1;
            int q = x >= 256 ? 127 : x <= -256 ? -128 : (int)(x + (x >= 0 ? .5f : -.5f)) + zero;
            m->buf[i][j] = (int8_t)(q > 127 ? 127 : q < -128 ? -128 : q);
        }
    }
    uint64_t start = shl_get_timespec();
    for (int i = 0; i < NIN; ++i)
        if (csinn_update_input(i, m->input[i], m->sess) <= 0) return -1;
    if (csinn_session_run(m->sess) <= 0) return -1;
    float ms = (shl_get_timespec() - start) / 1e6;
    for (int i = 0; i < NOUT; ++i) {
        struct csinn_tensor *out = m->out;
        out->data = NULL;
        if (csinn_get_output(i, out, m->sess) <= 0 || !out->data || !matches(out, outputs[i])) {
            fprintf(stderr, "Middle: unexpected output %d\n", i);
            return -1;
        }
        int n = count(outputs[i]);
        if (quantized(out)) {
            const int8_t *v = out->data;
            for (int j = 0; j < n; ++j) dest[j] = (v[j] - out->qinfo->zero_point) * out->qinfo->scale;
        } else if (out->dtype == CSINN_DTYPE_FLOAT32) {
            memcpy(dest, out->data, n * sizeof(float));
            for (int j = 0; j < n; ++j) if (!isfinite(dest[j])) return -1;
        } else return -1;
        dest += n;
    }
    return ms;
}

#ifdef MIDDLE_PROBE
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int size = 0, ni = 0, no = 0;
    for (int i = 0; i < NIN; ++i) ni += count(inputs[i]);
    for (int i = 0; i < NOUT; ++i) no += count(outputs[i]);
    float *data = (float *)get_binary_from_file(argv[2], &size);
    if (!data || size != (ni + no) * (int)sizeof(float)) return 1;
    struct middle *m = middle_open(argv[1]);
    float *actual = malloc(no * sizeof(float));
    int status = 1;
    if (!m || !actual) goto done;
    const float *src[3] = {data, NULL, NULL};
    for (int i = 1; i < NIN; ++i) src[i] = src[i-1] + count(inputs[i-1]);
    double sum = 0;
    for (int pass = 0; pass < 5; ++pass) {
        fprintf(stderr, "Middle: inference %d/5\n", pass + 1);
        float ms = middle_run(m, src[0], src[1], src[2], actual);
        if (!isfinite(ms) || ms < 0) goto done;
        if (pass) sum += ms;
        for (int i = 0, off = 0; i < NOUT; ++i) {
            double dot = 0, aa = 0, bb = 0;
            for (int j = 0; j < count(outputs[i]); ++j, ++off) {
                double a = actual[off], b = data[ni + off];
                dot += a*b; aa += a*a; bb += b*b;
            }
            double cosine = dot / sqrt(aa * bb);
            double relative = sqrt(fmax(0., aa + bb - 2*dot) / bb);
            if (pass == 4 || !(cosine >= .70 && relative <= .80))
                fprintf(stderr, "Middle: output %d cosine %.4f relative error %.4f\n", i, cosine, relative);
            if (!(cosine >= .70 && relative <= .80)) goto done;
        }
    }
    printf("Middle: SHL %.2f ms after warmup\n", sum/4);
    status = 0;
done:
    middle_close(m);
    free(actual);
    free(data);
    return status;
}
#endif
