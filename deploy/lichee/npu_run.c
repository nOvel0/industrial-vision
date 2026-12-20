/* Compile the graph on the board and check multiple SHL inferences through the Python bridge ABI. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INPUT_SIZE (3 * 640 * 640)

void *npu_open(const char *path);
void npu_close(void *handle);
int npu_output_size(void *handle, int index);
float npu_run(void *handle, const uint8_t *pixels, float *outputs);

int main(int argc, char **argv) {
    if (argc != 3 || atoi(argv[2]) < 2) {
        fprintf(stderr, "Usage: npu_run <hhb.bm> <passes, at least 2>\n");
        return 1;
    }

    fprintf(stderr, "SHL: opening %s\n", argv[1]);
    void *model = npu_open(argv[1]);
    if (model == NULL) {
        fprintf(stderr, "SHL could not open %s\n", argv[1]);
        return 1;
    }

    size_t output_values = 0;
    for (int i = 0, size; (size = npu_output_size(model, i)) > 0; i++) {
        output_values += size;
    }
    uint8_t *input = malloc(INPUT_SIZE);
    float *output = malloc(output_values * sizeof(*output));
    int status = 1;

    if (input != NULL && output != NULL && output_values > 0) {
        memset(input, 114, INPUT_SIZE);
        int loops = atoi(argv[2]);
        float total = 0;
        for (int i = 0; i < loops; i++) {
            fprintf(stderr, "SHL: inference %d/%d\n", i + 1, loops);
            float ms = npu_run(model, input, output);
            if (ms < 0) {
                fprintf(stderr, "SHL inference failed on pass %d\n", i + 1);
                goto done;
            }
            for (size_t j = 0; j < output_values; j++) {
                if (!isfinite(output[j])) {
                    fprintf(stderr, "SHL returned a non-finite value on pass %d\n", i + 1);
                    goto done;
                }
            }
            if (i > 0) total += ms;
        }
        printf("SHL TH1520: %d passes after warmup, mean %.2f ms, %zu output values\n",
               loops - 1, total / (loops - 1), output_values);
        status = 0;
    }

done:
    fprintf(stderr, "SHL: closing\n");
    free(input);
    free(output);
    npu_close(model);
    return status;
}
