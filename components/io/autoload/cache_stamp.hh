#pragma once

#include <Cellerator/io/source.hh>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace cellerator::io::autoload::detail {

inline constexpr uint64_t stamp_seed = 14695981039346656037ull;

inline uint64_t fingerprint(uint64_t hash, const void *data, size_t count) noexcept {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < count; ++i) { hash ^= bytes[i]; hash *= 1099511628211ull; }
    return hash;
}

inline uint64_t stamp_identity(uint64_t hash, const struct stat &value) noexcept {
    const uint64_t stamp[]{uint64_t(value.st_dev),uint64_t(value.st_ino),uint64_t(value.st_size),
        uint64_t(value.st_mtim.tv_sec),uint64_t(value.st_mtim.tv_nsec),
        uint64_t(value.st_ctim.tv_sec),uint64_t(value.st_ctim.tv_nsec)};
    return fingerprint(hash,stamp,sizeof(stamp));
}

inline uint64_t directory_identity(const char *path) noexcept {
    struct stat value{};
    if (stat(path,&value) || !S_ISDIR(value.st_mode)) return 0;
    const auto stamp = stamp_identity(stamp_seed,value);
    return stamp ? stamp : stamp_seed;
}

// Walking an immutable store uses space proportional to its depth, and a
// bounded number of entries per job. File content is left to the provider.
class TreeStamp {
public:
    TreeStamp() noexcept = default;
    TreeStamp(const TreeStamp &) = delete;
    TreeStamp &operator=(const TreeStamp &) = delete;
    ~TreeStamp() noexcept { reset(); }

    Status open(const char *path) noexcept {
        reset();
        const int fd = ::open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if (fd < 0) return Status::io_error;
        struct stat value{};
        if (fstat(fd,&value)) { close(fd); return Status::io_error; }
        push(fd,stamp_seed,value);
        return Status::ok;
    }

    Status step(uint64_t *stamp) noexcept {
        if (!stamp || !depth_) return Status::invalid_argument;
        for (size_t i = 0; i < 256; ++i) {
            auto &frame = frames_[depth_-1];
            const int parent = frame.fd;
            if (buffer_fd_ != parent) {
                if (frame.offset && lseek(parent,frame.offset,SEEK_SET) != frame.offset) return Status::io_error;
                buffer_fd_ = parent;
                cursor_ = end_ = 0;
            }
            if (cursor_ == end_) {
                const auto received = syscall(SYS_getdents64,parent,buffer_,sizeof(buffer_));
                if (received < 0) {
                    if (errno == EINTR) continue;
                    return Status::io_error;
                }
                cursor_ = 0; end_ = size_t(received);
            }
            if (!end_) {
                struct stat value{};
                if (fstat(parent,&value)) return Status::io_error;
                if (frame.identity != stamp_identity(stamp_seed,value)) return Status::stale;
                close(parent);
                buffer_fd_ = -1;
                if (--depth_) continue;
                const uint64_t totals[]{count_,sum_,xor_};
                *stamp = fingerprint(stamp_seed,totals,sizeof(totals));
                if (!*stamp) *stamp = stamp_seed;
                return Status::ok;
            }
            // Linux getdents64 records have two 64-bit fields, a 16-bit
            // record length, and one type byte before the terminated name.
            constexpr size_t name_offset = 19;
            if (end_-cursor_ <= name_offset) return Status::invalid_data;
            const auto *entry = buffer_+cursor_;
            const auto *name = reinterpret_cast<const char *>(entry+name_offset);
            int64_t offset;
            uint16_t length;
            __builtin_memcpy(&offset,entry+8,sizeof(offset));
            __builtin_memcpy(&length,entry+16,sizeof(length));
            if (length <= name_offset || length > end_-cursor_ ||
                !__builtin_memchr(name,0,length-name_offset)) return Status::invalid_data;
            cursor_ += length;
            frame.offset = off_t(offset);
            if (name[0] == '.' && (!name[1] || (name[1] == '.' && !name[2]))) continue;
            struct stat value{};
            if (fstatat(parent,name,&value,AT_SYMLINK_NOFOLLOW)) return Status::io_error;
            const auto path = fingerprint(frame.path,name,__builtin_strlen(name)+1);
            if (S_ISDIR(value.st_mode)) {
                if (depth_ == maximum_depth) return Status::capacity;
                const int fd = openat(parent,name,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
                if (fd < 0) return Status::io_error;
                struct stat opened{};
                if (fstat(fd,&opened) || stamp_identity(stamp_seed,value) != stamp_identity(stamp_seed,opened)) {
                    close(fd);
                    return Status::stale;
                }
                push(fd,path,opened);
            } else if (S_ISREG(value.st_mode)) add(path,value);
            else return Status::unsupported;
        }
        return Status::not_ready;
    }

    void reset() noexcept {
        while (depth_) close(frames_[--depth_].fd);
        buffer_fd_ = -1;
        cursor_ = end_ = 0;
        count_ = sum_ = xor_ = 0;
    }

private:
    static constexpr size_t maximum_depth = 64;
    struct Frame { int fd; off_t offset; uint64_t path, identity; };

    void add(uint64_t path, const struct stat &value) noexcept {
        const uint64_t type = value.st_mode&S_IFMT;
        uint64_t hash = stamp_identity(fingerprint(path,&type,sizeof(type)),value);
        // The traversal order depends on the filesystem's directory layout.
        // Use two commutative accumulators with distinct mixed inputs.
        sum_ += hash;
        hash ^= hash>>30; hash *= 0xbf58476d1ce4e5b9ull;
        hash ^= hash>>27; hash *= 0x94d049bb133111ebull;
        xor_ ^= hash^(hash>>31);
        ++count_;
    }

    void push(int fd, uint64_t path, const struct stat &value) noexcept {
        frames_[depth_++] = {fd,0,path,stamp_identity(stamp_seed,value)};
        add(path,value);
    }

    Frame frames_[maximum_depth]{};
    unsigned char buffer_[16u<<10];
    size_t depth_ = 0, cursor_ = 0, end_ = 0;
    int buffer_fd_ = -1;
    uint64_t count_ = 0, sum_ = 0, xor_ = 0;
};

} // namespace cellerator::io::autoload::detail
