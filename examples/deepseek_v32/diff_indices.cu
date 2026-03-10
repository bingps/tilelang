#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>
#include <unordered_set>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <cassert>
#include <cmath>
#include <string>
#include <cuda_bf16.h>
#include <cstdlib>
 
#ifndef DIFF_HASH_TABLE_SIZE
#define DIFF_HASH_TABLE_SIZE 8192
#endif

#ifndef FIND_DIFFERENCES_THREADS
#define FIND_DIFFERENCES_THREADS 1024
#endif

static_assert((DIFF_HASH_TABLE_SIZE & (DIFF_HASH_TABLE_SIZE - 1)) == 0,
              "DIFF_HASH_TABLE_SIZE must be a power of two");
static_assert(FIND_DIFFERENCES_THREADS > 0,
              "FIND_DIFFERENCES_THREADS must be positive");

#define DIFF_HASH_TABLE_MASK (DIFF_HASH_TABLE_SIZE - 1)

constexpr size_t DIFF_HASH_TABLE_BYTES =
    (size_t)DIFF_HASH_TABLE_SIZE * sizeof(unsigned long long);

 #define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(err); \
    } \
} while(0)
 
__device__ inline uint32_t hash_func(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return x;
}
 
__global__ void find_differences_kernel(
    const int32_t* __restrict__ index1,
    const int32_t* __restrict__ index2,
    int32_t* __restrict__ diff1,
    int* __restrict__ diff1_count,
    int32_t* __restrict__ diff2,
    int* __restrict__ diff2_count,
    int N)
{
    int b = (int)blockIdx.x;
    size_t base = (size_t)b * (size_t)N;
    const int32_t* __restrict__ b_index1 = index1 + base;
    const int32_t* __restrict__ b_index2 = index2 + base;
    int32_t* __restrict__ b_diff1 = diff1 + base;
    int32_t* __restrict__ b_diff2 = diff2 + base;
    int* __restrict__ b_diff1_count = diff1_count + b;
    int* __restrict__ b_diff2_count = diff2_count + b;
 
    extern __shared__ unsigned long long ht[];
    __shared__ int s_diff1_count;
    __shared__ int s_diff2_count;
 
    int tid = threadIdx.x;
 
    if (tid == 0) {
        s_diff1_count = 0;
        s_diff2_count = 0;
    }

    for (int i = tid; i < DIFF_HASH_TABLE_SIZE; i += blockDim.x) {
        ht[i] = 0ULL;
    }
    __syncthreads();
 
    for (int idx = tid; idx < N; idx += blockDim.x) {
        uint32_t key = (uint32_t)b_index1[idx];
        unsigned long long entry = (1ULL << 32) | key;
        uint32_t pos = hash_func(key) & DIFF_HASH_TABLE_MASK;
 
        uint32_t step = 1;
        while (true) {
            unsigned long long old = atomicCAS(&ht[pos], 0ULL, entry);
            if (old == 0ULL) break;
            // pos = (pos + 1) & DIFF_HASH_TABLE_MASK;
            pos = (pos + step) & DIFF_HASH_TABLE_MASK;
            step++;
        }
    }
    __syncthreads();
 
    for (int idx = tid; idx < N; idx += blockDim.x) {
        uint32_t key = (uint32_t)b_index2[idx];
        uint32_t pos = hash_func(key) & DIFF_HASH_TABLE_MASK;
        bool found = false;
 
        uint32_t step = 1;
        while (true) {
            unsigned long long old = ht[pos];
            if (old == 0ULL) break;
            if ((uint32_t)old == key && (old >> 32) == 1ULL) {
                unsigned long long expected = (1ULL << 32) | key;
                unsigned long long desired  = (2ULL << 32) | key;
                atomicCAS(&ht[pos], expected, desired);
                found = true;
                break;
            }
            // pos = (pos + 1) & DIFF_HASH_TABLE_MASK;
            pos = (pos + step) & DIFF_HASH_TABLE_MASK;
            step++;
        }
 
        if (!found) {
            int out_idx = atomicAdd(&s_diff2_count, 1);
            b_diff2[out_idx] = (int32_t)key;
        }
    }
    __syncthreads();
 
    for (int i = tid; i < DIFF_HASH_TABLE_SIZE; i += blockDim.x) {
        unsigned long long val = ht[i];
        if ((val >> 32) == 1ULL) {
            int out_idx = atomicAdd(&s_diff1_count, 1);
            b_diff1[out_idx] = (int32_t)(val & 0xFFFFFFFF);
        }
    }

    __syncthreads();

    if (tid == 0) {
        *b_diff1_count = s_diff1_count;
        *b_diff2_count = s_diff2_count;
    }
}

__global__ void init_kv_kernel(__nv_bfloat16* __restrict__ kv, int max_indices, int D) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)max_indices * (size_t)D;
    if (i >= total) return;
    int d = (int)(i % (size_t)D);
    int idx = (int)(i / (size_t)D);
    kv[i] = __float2bfloat16_rn((float)idx * 0.001f + (float)d * 0.01f);
}

__global__ void copy_diff_kernel(
    const int32_t* __restrict__ src_idx,
    const int32_t* __restrict__ dst_idx,
    int pair_count,
    __nv_bfloat16* __restrict__ kv,
    int D)
{
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)pair_count * (size_t)D;
    if (i >= total) return;
    int d = (int)(i % (size_t)D);
    int p = (int)(i / (size_t)D);
    int32_t s = src_idx[p];
    int32_t t = dst_idx[p];
    kv[(size_t)t * (size_t)D + (size_t)d] = kv[(size_t)s * (size_t)D + (size_t)d];
}
 
static void generate_pair(
    int32_t* out1,
    int32_t* out2,
    int N,
    int diff_count_target,
    int32_t max_indices,
    std::mt19937& rng)
{
    std::uniform_int_distribution<int32_t> dist(0, max_indices - 1);
    std::unordered_set<int32_t> used;
    used.reserve((size_t)N + (size_t)diff_count_target);
 
    auto draw_unique = [&]() -> int32_t {
        while (true) {
            int32_t v = dist(rng);
            if (used.insert(v).second) return v;
        }
    };
 
    const int common_count = N - diff_count_target;
    for (int i = 0; i < common_count; ++i) {
        int32_t v = draw_unique();
        out1[i] = v;
        out2[i] = v;
    }
    for (int i = 0; i < diff_count_target; ++i) {
        out1[common_count + i] = draw_unique();
        out2[common_count + i] = draw_unique();
    }
 
    std::shuffle(out1, out1 + N, rng);
    std::shuffle(out2, out2 + N, rng);
}
 
static std::pair<std::vector<int32_t>, std::vector<int32_t>> cpu_diff(
    const int32_t* a,
    const int32_t* b,
    int N)
{
    std::unordered_set<int32_t> set_a(a, a + N);
    std::unordered_set<int32_t> set_b(b, b + N);
    std::vector<int32_t> d1;
    std::vector<int32_t> d2;
    d1.reserve(N);
    d2.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (set_b.find(a[i]) == set_b.end()) d1.push_back(a[i]);
        if (set_a.find(b[i]) == set_a.end()) d2.push_back(b[i]);
    }
    std::sort(d1.begin(), d1.end());
    std::sort(d2.begin(), d2.end());
    return {std::move(d1), std::move(d2)};
}

static void generate_pairs(
    int32_t* out_src,
    int32_t* out_dst,
    int pair_count,
    int32_t max_indices,
    std::mt19937& rng)
{
    std::uniform_int_distribution<int32_t> dist(0, max_indices - 1);
    std::unordered_set<int32_t> used_src;
    std::unordered_set<int32_t> used_dst;
    used_src.reserve((size_t)pair_count * 2);
    used_dst.reserve((size_t)pair_count * 2);
    for (int i = 0; i < pair_count; ++i) {
        int32_t s = 0;
        while (true) {
            s = dist(rng);
            if (used_src.insert(s).second) break;
        }
        int32_t t = 0;
        while (true) {
            t = dist(rng);
            if (t != s && used_dst.insert(t).second) break;
        }
        out_src[i] = s;
        out_dst[i] = t;
    }
}
 
int main(int argc, char** argv) {
    const int MAX_BS = 1;
    const int N = 2048;
    int diff_count_target = 48;
    bool only_find_differences = false;
    constexpr int32_t MAX_INDICES = 1 << 20;
    const int KV_D = 576;
 
    assert((MAX_BS & (MAX_BS - 1)) == 0);
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--only-find-differences") {
            only_find_differences = true;
            continue;
        }

        char* end = nullptr;
        long parsed = std::strtol(argv[i], &end, 10);
        if (end != nullptr && *end == '\0') {
            diff_count_target = static_cast<int>(parsed);
            continue;
        }

        std::cerr << "Unknown argument: " << arg << "\n"
                  << "Usage: " << argv[0] << " [diff_count_target] [--only-find-differences]\n"
                  << "  diff_count_target must be in [1, " << N << "]\n"
                  << "  --only-find-differences skips copy_diff validation and benchmark" << std::endl;
        return 1;
    }
    if (diff_count_target <= 0 || diff_count_target > N) {
        std::cerr << "Usage: " << argv[0] << " [diff_count_target] [--only-find-differences]\n"
                  << "  diff_count_target must be in [1, " << N << "]\n"
                  << "  --only-find-differences skips copy_diff validation and benchmark" << std::endl;
        return 1;
    }
    assert(MAX_INDICES >= (N + diff_count_target));
 
    std::cout << "Config: MAX_BS=" << MAX_BS
              << ", N=" << N
              << ", differences=" << diff_count_target
              << ", only_find_differences=" << (only_find_differences ? "true" : "false")
              << ", KV_D=" << KV_D
              << std::endl;
 
    std::vector<int32_t> h_index1((size_t)MAX_BS * (size_t)N);
    std::vector<int32_t> h_index2((size_t)MAX_BS * (size_t)N);
    std::mt19937 rng(42);
 
    int32_t *d_index1 = nullptr, *d_index2 = nullptr, *d_diff1 = nullptr, *d_diff2 = nullptr;
    int *d_diff1_count = nullptr, *d_diff2_count = nullptr;
    __nv_bfloat16 *d_kv = nullptr;
    int32_t *d_pair_src = nullptr, *d_pair_dst = nullptr;
 
    CUDA_CHECK(cudaMalloc(&d_index1, (size_t)MAX_BS * (size_t)N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_index2, (size_t)MAX_BS * (size_t)N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff1, (size_t)MAX_BS * (size_t)N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff2, (size_t)MAX_BS * (size_t)N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff1_count, (size_t)MAX_BS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_diff2_count, (size_t)MAX_BS * sizeof(int)));
    if (!only_find_differences) {
        CUDA_CHECK(cudaMalloc(&d_kv, (size_t)MAX_INDICES * (size_t)KV_D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pair_src, (size_t)MAX_BS * (size_t)diff_count_target * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_dst, (size_t)MAX_BS * (size_t)diff_count_target * sizeof(int32_t)));
    }

    {
        int device = 0;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        if (DIFF_HASH_TABLE_BYTES > (size_t)prop.sharedMemPerBlockOptin) {
            std::cerr << "DIFF_HASH_TABLE_SIZE=" << DIFF_HASH_TABLE_SIZE
                      << " requires " << DIFF_HASH_TABLE_BYTES
                      << " bytes of shared memory, but device supports at most "
                      << prop.sharedMemPerBlockOptin << " opt-in bytes per block"
                      << std::endl;
            return 1;
        }
        if (DIFF_HASH_TABLE_BYTES > (size_t)prop.sharedMemPerBlock) {
            CUDA_CHECK(cudaFuncSetAttribute(
                find_differences_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)DIFF_HASH_TABLE_BYTES));
        }
    }

    auto launch_find_differences = [&](int bs) {
        find_differences_kernel<<<bs, FIND_DIFFERENCES_THREADS, DIFF_HASH_TABLE_BYTES>>>(
            d_index1,
            d_index2,
            d_diff1,
            d_diff1_count,
            d_diff2,
            d_diff2_count,
            N);
    };
 
    auto run_validate = [&](int bs) {
        for (int b = 0; b < bs; ++b) {
            generate_pair(
                h_index1.data() + (size_t)b * (size_t)N,
                h_index2.data() + (size_t)b * (size_t)N,
                N,
                diff_count_target,
                MAX_INDICES,
                rng);
        }
 
        CUDA_CHECK(cudaMemcpy(
            d_index1,
            h_index1.data(),
            (size_t)bs * (size_t)N * sizeof(int32_t),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            d_index2,
            h_index2.data(),
            (size_t)bs * (size_t)N * sizeof(int32_t),
            cudaMemcpyHostToDevice));
 
        launch_find_differences(bs);
        CUDA_CHECK(cudaDeviceSynchronize());
 
        std::vector<int> h_c1(bs, 0), h_c2(bs, 0);
        CUDA_CHECK(cudaMemcpy(h_c1.data(), d_diff1_count, (size_t)bs * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_c2.data(), d_diff2_count, (size_t)bs * sizeof(int), cudaMemcpyDeviceToHost));
 
        std::vector<int32_t> h_d1((size_t)bs * (size_t)N);
        std::vector<int32_t> h_d2((size_t)bs * (size_t)N);
        CUDA_CHECK(cudaMemcpy(h_d1.data(), d_diff1, (size_t)bs * (size_t)N * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_d2.data(), d_diff2, (size_t)bs * (size_t)N * sizeof(int32_t), cudaMemcpyDeviceToHost));
 
        for (int b = 0; b < bs; ++b) {
            if (h_c1[b] != diff_count_target || h_c2[b] != diff_count_target) {
                std::cerr << "Validation FAILED on bs=" << bs << ", batch=" << b
                          << " count diff1=" << h_c1[b] << " diff2=" << h_c2[b] << std::endl;
                exit(1);
            }
            auto ref = cpu_diff(
                h_index1.data() + (size_t)b * (size_t)N,
                h_index2.data() + (size_t)b * (size_t)N,
                N);
 
            std::vector<int32_t> gd1(h_d1.begin() + (size_t)b * (size_t)N,
                                     h_d1.begin() + (size_t)b * (size_t)N + (size_t)h_c1[b]);
            std::vector<int32_t> gd2(h_d2.begin() + (size_t)b * (size_t)N,
                                     h_d2.begin() + (size_t)b * (size_t)N + (size_t)h_c2[b]);
            std::sort(gd1.begin(), gd1.end());
            std::sort(gd2.begin(), gd2.end());
 
            if (ref.first != gd1 || ref.second != gd2) {
                std::cerr << "Validation FAILED on bs=" << bs << ", batch=" << b << std::endl;
                exit(1);
            }
        }
    };
 
    run_validate(1);
 
    const int WARMUP = 100;
    const int ITERS = 10000;
 
    std::cout << "========================================" << std::endl;
    std::cout << "Benchmark: avg launch latency (us)" << std::endl;
    std::cout << "bs,avg_us" << std::endl;
 
    for (int bs = 1; bs <= MAX_BS; bs <<= 1) {
        for (int b = 0; b < bs; ++b) {
            generate_pair(
                h_index1.data() + (size_t)b * (size_t)N,
                h_index2.data() + (size_t)b * (size_t)N,
                N,
                diff_count_target,
                MAX_INDICES,
                rng);
        }
        CUDA_CHECK(cudaMemcpy(
            d_index1,
            h_index1.data(),
            (size_t)bs * (size_t)N * sizeof(int32_t),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            d_index2,
            h_index2.data(),
            (size_t)bs * (size_t)N * sizeof(int32_t),
            cudaMemcpyHostToDevice));
 
        for (int i = 0; i < WARMUP; ++i) {
            launch_find_differences(bs);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
 
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
 
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < ITERS; ++i) {
            launch_find_differences(bs);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
 
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
 
        double avg_us = (ms * 1000.0) / ITERS;
        std::cout << bs << "," << avg_us << std::endl;
    }
 
    std::cout << "========================================" << std::endl;

    if (!only_find_differences) {
        std::vector<int32_t> h_pair_src((size_t)MAX_BS * (size_t)diff_count_target);
        std::vector<int32_t> h_pair_dst((size_t)MAX_BS * (size_t)diff_count_target);

        {
            const int bs = 1;
            const int pair_count = bs * diff_count_target;
            for (int b = 0; b < bs; ++b) {
                generate_pairs(
                    h_pair_src.data() + (size_t)b * (size_t)diff_count_target,
                    h_pair_dst.data() + (size_t)b * (size_t)diff_count_target,
                    diff_count_target,
                    MAX_INDICES,
                    rng);
            }
            CUDA_CHECK(cudaMemcpy(d_pair_src, h_pair_src.data(), (size_t)pair_count * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pair_dst, h_pair_dst.data(), (size_t)pair_count * sizeof(int32_t), cudaMemcpyHostToDevice));

            {
                size_t total = (size_t)MAX_INDICES * (size_t)KV_D;
                int threads = 256;
                int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
                init_kv_kernel<<<blocks, threads>>>(d_kv, MAX_INDICES, KV_D);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            {
                size_t total = (size_t)pair_count * (size_t)KV_D;
                int threads = 256;
                int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
                copy_diff_kernel<<<blocks, threads>>>(d_pair_src, d_pair_dst, pair_count, d_kv, KV_D);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            int check_pairs = std::min(4, pair_count);
            std::vector<__nv_bfloat16> row((size_t)KV_D);
            for (int i = 0; i < check_pairs; ++i) {
                int32_t s = h_pair_src[i];
                int32_t t = h_pair_dst[i];
                CUDA_CHECK(cudaMemcpy(row.data(), d_kv + (size_t)t * (size_t)KV_D, (size_t)KV_D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (int d = 0; d < KV_D; ++d) {
                    float val = (float)s * 0.001f + (float)d * 0.01f;
                    float expected = __bfloat162float(__float2bfloat16_rn(val));
                    float got = __bfloat162float(row[(size_t)d]);
                    if (std::fabs(got - expected) > 1e-6f) {
                        std::cerr << "copy_diff validation failed at pair " << i << " d=" << d
                                  << " src=" << s << " dst=" << t
                                  << " got=" << got << " expected=" << expected << std::endl;
                        return 1;
                    }
                }
            }
        }

        std::cout << "Benchmark: copy_diff avg latency (us)" << std::endl;
        std::cout << "bs,avg_us" << std::endl;
        for (int bs = 1; bs <= MAX_BS; bs <<= 1) {
            const int pair_count = bs * diff_count_target;
            for (int b = 0; b < bs; ++b) {
                generate_pairs(
                    h_pair_src.data() + (size_t)b * (size_t)diff_count_target,
                    h_pair_dst.data() + (size_t)b * (size_t)diff_count_target,
                    diff_count_target,
                    MAX_INDICES,
                    rng);
            }
            CUDA_CHECK(cudaMemcpy(d_pair_src, h_pair_src.data(), (size_t)pair_count * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pair_dst, h_pair_dst.data(), (size_t)pair_count * sizeof(int32_t), cudaMemcpyHostToDevice));

            {
                size_t total = (size_t)MAX_INDICES * (size_t)KV_D;
                int threads = 256;
                int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
                init_kv_kernel<<<blocks, threads>>>(d_kv, MAX_INDICES, KV_D);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int i = 0; i < WARMUP; ++i) {
                size_t total = (size_t)pair_count * (size_t)KV_D;
                int threads = 256;
                int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
                copy_diff_kernel<<<blocks, threads>>>(d_pair_src, d_pair_dst, pair_count, d_kv, KV_D);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));

            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < ITERS; ++i) {
                size_t total = (size_t)pair_count * (size_t)KV_D;
                int threads = 256;
                int blocks = (int)((total + (size_t)threads - 1) / (size_t)threads);
                copy_diff_kernel<<<blocks, threads>>>(d_pair_src, d_pair_dst, pair_count, d_kv, KV_D);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));

            double avg_us = (ms * 1000.0) / ITERS;
            std::cout << bs << "," << avg_us << std::endl;
        }
    }
 
    CUDA_CHECK(cudaFree(d_index1));
    CUDA_CHECK(cudaFree(d_index2));
    CUDA_CHECK(cudaFree(d_diff1));
    CUDA_CHECK(cudaFree(d_diff2));
    CUDA_CHECK(cudaFree(d_diff1_count));
    CUDA_CHECK(cudaFree(d_diff2_count));
    if (d_kv != nullptr) CUDA_CHECK(cudaFree(d_kv));
    if (d_pair_src != nullptr) CUDA_CHECK(cudaFree(d_pair_src));
    if (d_pair_dst != nullptr) CUDA_CHECK(cudaFree(d_pair_dst));
 
    return 0;
}
 
// nvcc -O3 -std=c++17 -arch=native diff_indices.cu -o diff_indices
// nvcc -O3 -std=c++17 -arch=native -DDIFF_HASH_TABLE_SIZE=8192 diff_indices.cu -o diff_indices
// ncu -o find_differences_report --kernel-name-base demangled --kernel-name regex:find_differences_kernel ./diff_indices 1 --only-find-differences
