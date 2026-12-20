// SPDX-License-Identifier: AGPL-3.0-or-later
// f(0) .. f(n - 1), each once, on as many threads as the machine has: a world's paint is thousands of pictures to
// make or read, which one thread takes many seconds over (Forma's NativeFormat, Spatia's readers). f must be safe to
// run on several threads at once.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace animus {

template <class F> void parallelFor(size_t n, F&& f) {
    const size_t k = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
    if (k <= 1 || n < 4) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(k);
    for (size_t t = 0; t < k; ++t)
        threads.emplace_back([&] {
            for (size_t i; (i = next++) < n;) f(i);
        });
    for (std::thread& t : threads) t.join();
}

} // namespace animus
