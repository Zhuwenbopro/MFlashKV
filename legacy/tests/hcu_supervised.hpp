#pragma once
// A supervised read uses a private, exact-size reference in tmpfs. Never print its contents.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace supervised {
inline bool monitored() {
    struct stat s{};
    if (lstat("ABORT", &s) == 0 || errno != ENOENT)
        return false;
    int fd = open("monitor.pid", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return false;
    char pid[24]{};
    const auto n = read(fd, pid, sizeof(pid) - 1);
    close(fd);
    int p = 0;
    return n > 0 && std::sscanf(pid, "%d", &p) == 1 && p > 1 && !kill(p, 0) &&
           !lstat("monitor.ready", &s) && S_ISREG(s.st_mode) && !s.st_uid;
}

// Ask the external monitor for a fresh health sample before each batch.
// Never stop between an accepted submission and its matching wait.
inline bool permit() {
    struct stat s{};
    if (!monitored() || !lstat("gate.ok", &s) || errno != ENOENT)
        return false;
    int fd = open("gate.request", O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0 || close(fd))
        return false;
    for (unsigned i = 0; i < 500; ++i) {
        if (!monitored())
            return false;
        if (!lstat("gate.ok", &s))
            return S_ISREG(s.st_mode) && !s.st_uid && !unlink("gate.ok") && monitored();
        if (errno != ENOENT)
            return false;
        usleep(10000);
    }
    return false;
}

template <typename Buffer>
bool reference(Buffer& out) {
    struct stat s{};
    struct statfs fs{};
    if (getuid() || geteuid() || stat(".", &s) || s.st_uid || (s.st_mode & 0077) ||
        statfs(".", &fs) || fs.f_type != TMPFS_MAGIC || !monitored())
        return false;
    const int fd = open("ref.bin", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return false;
    const bool ok = !fstat(fd, &s) && S_ISREG(s.st_mode) && !s.st_uid && !(s.st_mode & 0077) &&
                    s.st_size == static_cast<off_t>(out.size()) &&
                    read(fd, out.data(), out.size()) == static_cast<ssize_t>(out.size());
    close(fd);
    return ok;
}

[[noreturn]] inline void quarantine() {
    std::fprintf(stderr, "QUARANTINE pid=%d retain HIP, peer and controller ownership\n", getpid());
    std::fflush(nullptr);
    for (;;)
        pause();
}
} // namespace supervised
