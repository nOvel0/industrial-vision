/* Библиотека для вызова INT8-модели на ускорителе NPU из Python (через ctypes).
 *
 * Собирается на плате вместе с файлами, которые создал конвертер HHB:
 * model.c — граф модели, io.c — чтение файлов. Сам граф ускорителю передаёт библиотека SHL.
 * Python открывает сессию, читает размеры выходов, запускает граф и закрывает сессию.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "io.h"
#include "shl_ref.h"

#define INPUT_SIZE (1 * 3 * 640 * 640)

void *csinn_(char *params);                                                   /* из model.c: строит граф */
struct npu_model {
    void *sess;                       /* сессия SHL: граф, загруженный в ускоритель */
    int8_t *input;                    /* вход int8 в памяти, выровненной по странице: NPU берёт её без копии */
    int8_t lut[256];                  /* байт пикселя 0…255 → значение int8 по шкале входа модели */
    struct csinn_tensor *tensor;      /* описание входа для SHL */
    struct csinn_tensor *output;      /* сюда SHL кладёт очередной выход */
    char *params;
};

void npu_close(void *handle) {
    struct npu_model *model = handle;
    if (model == NULL) return;
    if (model->sess != NULL) {
        csinn_session_deinit(model->sess);
        csinn_free_session(model->sess);
    }
    if (model->tensor != NULL) csinn_free_tensor(model->tensor);
    if (model->output != NULL) csinn_free_tensor(model->output);
    free(model->input);
    free(model->params);
    free(model);
}

/* Открывает модель. Файл с готовым графом NPU загружается сразу, файл только с весами — строится около 30 с. */
void *npu_open(const char *path) {
    int size;
    char *params = get_binary_from_file(path, &size);
    if (params == NULL || size < 4128 + (int)sizeof(struct shl_bm_sections)) {
        free(params);
        return NULL;
    }
    struct npu_model *model = calloc(1, sizeof(struct npu_model));
    if (model == NULL) {
        free(params);
        return NULL;
    }
    model->params = params;
    struct shl_bm_sections *section = (struct shl_bm_sections *)(params + 4128);
    if (section->graph_offset) {
        model->sess = csinn_import_binary_model(params);
    } else if (section->params_offset > 0 && (int64_t)section->params_offset * 4096 < size) {
        model->sess = csinn_(params + (int64_t)section->params_offset * 4096);
    }
    if (model->sess == NULL || posix_memalign((void **)&model->input, 4096, INPUT_SIZE) != 0) {
        npu_close(model);
        return NULL;
    }

    /* Шкала входа: q = round(x / scale) + zero_point, где x = байт / 255. Считается один раз для всех 256 байт. */
    struct csinn_tensor *info = csinn_alloc_tensor(NULL);
    if (info == NULL || csinn_get_input(0, info, model->sess) <= 0 ||
        info->dtype != CSINN_DTYPE_INT8 || csinn_tensor_size(info) != INPUT_SIZE ||
        info->quant_channel != 1 || info->qinfo == NULL || info->qinfo->scale <= 0) {
        if (info != NULL) csinn_free_tensor(info);
        npu_close(model);
        return NULL;
    }
    for (int byte = 0; byte < 256; byte++) {
        int q = (int)lroundf(byte / 255.0f / info->qinfo->scale) + info->qinfo->zero_point;
        model->lut[byte] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }
    csinn_free_tensor(info);

    model->tensor = csinn_alloc_tensor(NULL);
    model->output = csinn_alloc_tensor(NULL);
    if (model->tensor == NULL || model->output == NULL) {
        npu_close(model);
        return NULL;
    }
    model->tensor->dtype = CSINN_DTYPE_INT8;
    model->tensor->layout = CSINN_LAYOUT_NCHW;
    model->tensor->dim_count = 4;
    model->tensor->dim[0] = 1;
    model->tensor->dim[1] = 3;
    model->tensor->dim[2] = 640;
    model->tensor->dim[3] = 640;
    model->tensor->data = model->input;
    return model;
}

/* Число значений в выходе с номером index; -1, если такого выхода нет. */
int npu_output_size(void *handle, int index) {
    struct npu_model *model = handle;
    if (index < 0 || index >= csinn_get_output_number(model->sess)) {
        return -1;
    }
    model->output->data = NULL;
    if (csinn_get_output(index, model->output, model->sess) <= 0) return -1;
    return csinn_tensor_size(model->output);
}

/* Один проход сети. pixels — кадр 3×640×640 в байтах (RGB, сначала весь R, потом G, потом B).
 * outputs — массив float32, куда подряд записываются все выходы модели. Возвращает время работы NPU в мс. */
float npu_run(void *handle, const uint8_t *pixels, float *outputs) {
    struct npu_model *model = handle;
    for (int i = 0; i < INPUT_SIZE; i++) {
        model->input[i] = model->lut[pixels[i]];
    }
    uint64_t start = shl_get_timespec();
    if (csinn_update_input(0, model->tensor, model->sess) <= 0 ||
        csinn_session_run(model->sess) <= 0) return -1;
    float npu_ms = (shl_get_timespec() - start) / 1e6;

    int position = 0;
    for (int k = 0; k < csinn_get_output_number(model->sess); k++) {
        model->output->data = NULL;
        if (csinn_get_output(k, model->output, model->sess) <= 0 ||
            model->output->data == NULL || model->output->layout != CSINN_LAYOUT_NCHW) return -1;
        struct csinn_tensor *out = model->output;
        int size = csinn_tensor_size(out);
        if (out->dtype == CSINN_DTYPE_FLOAT32) {
            const float *data = out->data;
            for (int i = 0; i < size; i++) outputs[position++] = data[i];
        } else if (out->dtype == CSINN_DTYPE_INT8 && out->quant_channel == 1 && out->qinfo != NULL) {
            const int8_t *q = out->data;
            float scale = out->qinfo->scale;
            int zero_point = out->qinfo->zero_point;
            for (int i = 0; i < size; i++) outputs[position++] = (q[i] - zero_point) * scale;
        } else {
            return -1;
        }
    }
    return npu_ms;
}
