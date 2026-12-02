// Optional benchmark-only interception supplies addresses missing from the
// Nsight Systems memcpy table. Timing runs do not load this library.
#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {

using Copy = cudaError_t (*)(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);

Copy find_copy(const char *name) {
    auto *symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        const auto library = dlopen("libcudart.so.12", RTLD_NOLOAD | RTLD_NOW);
        if (library) symbol = dlsym(library, name);
    }
    if (!symbol) {
        std::fprintf(stderr, "SELL trace could not resolve CUDA copy symbol %s\n", name);
        std::abort();
    }
    return reinterpret_cast<Copy>(symbol);
}

cudaError_t trace_copy(Copy call, void *target, const void *source, size_t bytes,
                       cudaMemcpyKind kind, cudaStream_t stream) {
    if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDefault)
        return call(target, source, bytes, kind, stream);
    char tag[160];
    std::snprintf(tag, sizeof(tag), "sell-copy/%p/%p/%zu", source, target, bytes);
    nvtxRangePushA(tag);
    const auto result = call(target, source, bytes, kind, stream);
    nvtxRangePop();
    return result;
}

} // namespace

extern "C" cudaError_t cudaMemcpyAsync(void *target, const void *source, size_t bytes,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
    static const auto copy = find_copy("cudaMemcpyAsync");
    return trace_copy(copy, target, source, bytes, kind, stream);
}

extern "C" cudaError_t cudaMemcpyAsync_ptsz(void *target, const void *source, size_t bytes,
                                            cudaMemcpyKind kind, cudaStream_t stream) {
    static const auto copy = find_copy("cudaMemcpyAsync_ptsz");
    return trace_copy(copy, target, source, bytes, kind, stream);
}
