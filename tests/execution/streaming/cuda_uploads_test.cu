#include <Cellerator/execution/streaming/cuda_uploads.cuh>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mem = cellerator::memory;
namespace gpu = mem::cuda;
namespace plan = cellerator::execution::planning;
using namespace cellerator::execution::streaming;
using mem::status;

namespace {

void require(bool ok, const char *description) {
    if (ok) return;
    std::fprintf(stderr, "planned CUDA uploads: %s\n", description);
    std::exit(1);
}

void require(status result, const char *description) { require(result == status::success, description); }

__host__ __device__ unsigned char pattern(unsigned packet, size_t i) {
    return static_cast<unsigned char>(i*31 + packet*71 + 17);
}

// Read the entire payload, including a physical-to-logical two-row map in
// its last two bytes. Publish a token to the next reader on another stream.
__global__ void consume(const unsigned char *data, size_t bytes, unsigned packet,
                        const unsigned *previous, unsigned *out) {
    bool ok = !previous || *previous == 1;
    for (size_t i = 0; i < bytes-2; ++i) ok &= data[i] == pattern(packet,i);
    const unsigned i = data[bytes-2], j = data[bytes-1];
    unsigned rows[2]{};
    if (i < 2 && j < 2) { rows[i] = data[0]; rows[j] = data[1]; }
    *out = ok && rows[0] == pattern(packet,1) && rows[1] == pattern(packet,0);
}

struct Host {
    gpu::PinnedBuffer storage;
    unsigned released = 0;

    Host(size_t bytes, unsigned packet) : storage(bytes) { fill(packet); }
    void fill(unsigned packet) {
        auto *p = static_cast<unsigned char *>(storage.data());
        for (size_t i = 0; i < storage.bytes(); ++i) p[i] = pattern(packet,i);
        p[storage.bytes()-2] = 1; p[storage.bytes()-1] = 0;
        released = 0;
    }
    PreparedHostPacket source() { return {storage.data(), storage.bytes(), this, release}; }
    static void release(void *context) noexcept {
        auto &host = *static_cast<Host *>(context);
        ++host.released;
        std::memset(host.storage.data(), 0, host.storage.bytes());
    }
};

void test() {
    mem::StripedBuffer arena(256);
    gpu::Stream copy, a, b;
    gpu::Event ready[4], last[4];
    Host hosts[]{{160,0}, {128,1}, {64,2}, {224,3}};
    UploadSlot slots[4];
    for (unsigned i = 0; i < 4; ++i) slots[i] = {hosts[i].source(), &ready[i], &last[i]};
    slots[3].host = {}; // Supply it only when epoch 1 is ready for submission.
    plan::PacketSpan spans[]{{0,160}, {64,128}, {192,64}, {0,224}};
    size_t offsets[]{0,4,6,7,8};
    plan::PacketTransfer segments[]{
        {0,0,160}, {1,96,11}, {1,107,21}, {2,0,64},
        {1,0,96}, {3,0,64}, {3,64,128}, {3,192,32}
    };
    const plan::PacketUploadPlan plan{spans, offsets, segments, 8, 8};
    CudaUploads uploads;
    slots[3].last_reader = &ready[0];
    require(uploads.prepare(arena,copy,plan,slots,4) == status::invalid_argument,
            "reject distant event alias across roles");
    slots[3].last_reader = &last[3];
    segments[1].offset = 95;
    require(uploads.prepare(arena,copy,plan,slots,4) == status::invalid_argument,
            "reject overwrite of unretired range");
    segments[1].offset = 96;
    segments[2].offset = 106;
    require(uploads.prepare(arena,copy,plan,slots,4) == status::invalid_argument,
            "reject duplicate byte plus gap in a packet");
    segments[2].offset = 107;
    require(uploads.prepare(arena,copy,plan,slots,4), "prepare valid plan");
    require(uploads.submit(), "submit first upload group");
    copy.synchronize();
    require(uploads.progress(), "retire completed host leases");
    require(hosts[0].released == 1 && hosts[1].released == 0 && hosts[2].released == 1 &&
            !ready[1].recorded(), "first group may complete a future packet before its predecessor");
    require(!slots[1].host.data, "first segment transfers ownership");
    slots[1].host = {hosts[0].storage.data(), spans[1].bytes}; // The accepted source remains the original lease.

    gpu::DeviceBuffer flags(4*sizeof(unsigned));
    auto *out = static_cast<unsigned *>(flags.data());
    const auto read = [&](size_t packet, gpu::Stream &compute, unsigned flag) {
        gpu::ConstDeviceView view;
        require(uploads.wait_reader(packet,compute,&view), "order SELL reader");
        require(view.bytes == spans[packet].bytes, "expose the complete span");
        consume<<<1,1,0,compute.get()>>>(static_cast<const unsigned char *>(view.data), view.bytes,
                                         packet, flag ? out+flag-1 : nullptr, out+flag);
        gpu::check(cudaGetLastError(), "launch payload reader");
    };
    const auto check = [&](unsigned count) {
        gpu::PinnedBuffer readback(flags.bytes());
        flags.download_async(readback.data(), flags.bytes(), copy);
        copy.synchronize();
        const auto *seen = static_cast<const unsigned *>(readback.data());
        for (unsigned i = 0; i < count; ++i) require(seen[i] == 1, "reader observed intact bytes and prior reader");
    };
    read(0,a,0);
    require(uploads.retire(0) == status::invalid_state, "reader must be noted before retirement");
    require(uploads.note_reader(0,a), "note forward reader");
    read(0,b,1);
    require(uploads.note_reader(0,b), "note final reader on another stream");
    require(uploads.retire(0) == status::invalid_argument, "missing future lease can be supplied and retried");
    slots[3].host = hosts[3].source();
    require(uploads.retire(0), "wait for both readers before finishing successor");
    gpu::ConstDeviceView stale;
    require(uploads.wait_reader(0,a,&stale) == status::invalid_argument, "deny a retired occurrence");
    read(1,a,2);
    require(uploads.note_reader(1,a), "note successor reader");
    require(uploads.retire(1), "submit middle bytes of late packet");
    require(uploads.retire(2), "advance over unused packet");
    read(3,b,3);
    require(uploads.note_reader(3,b), "note late packet reader");
    require(uploads.drain(), "drain without retiring final packet");
    check(4);
    for (auto &host : hosts) require(host.released == 1, "host callback exactly once");

    for (unsigned i = 0; i < 4; ++i) {
        hosts[i].fill(i);
        slots[i].host = hosts[i].source();
    }
    require(uploads.prepare(arena,copy,plan,slots,4), "rebind after drain");
    require(uploads.submit(), "partially upload successor again");
    read(0,a,0);
    require(uploads.drain(), "drain with an open reader and pending packet");
    check(1);
    require(hosts[0].released == 1 && hosts[1].released == 1 && hosts[2].released == 1 &&
            hosts[3].released == 0, "drain returns partial leases and leaves untouched leases with caller");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    test();
}
