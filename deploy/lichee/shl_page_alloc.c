#define _POSIX_C_SOURCE 200112L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* SHL's weak allocator is also used for tensors passed between CPU and NPU
 * subgraphs. Keep the memory zeroed and free()-compatible, with page alignment
 * for buffers large enough to hold those tensors. */
void *shl_mem_alloc(int64_t size) {
    if (size <= 0 || (uint64_t)size > SIZE_MAX) {
        return NULL;
    }

    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || size < page) {
        return calloc(1, (size_t)size);
    }

    size_t alignment = (size_t)page;
    size_t bytes = (size_t)size;
    size_t padding = (alignment - bytes % alignment) % alignment;
    if (bytes > SIZE_MAX - padding) {
        return NULL;
    }

    void *data = NULL;
    if (posix_memalign(&data, alignment, bytes + padding) != 0) {
        return NULL;
    }
    return memset(data, 0, bytes + padding);
}
