#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>
#include <unordered_set>
#include <cstdint>
#include <cassert>

// --- CUDA 错误检查宏 ---
#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(err); \
    } \
} while(0)

// --- CUDA Kernel (与前文一致) ---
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
    int* __restrict__ diff2_count) 
{
    __shared__ unsigned long long ht[4096];
    __shared__ int s_diff1_count;
    __shared__ int s_diff2_count;

    int tid = threadIdx.x;

    if (tid == 0) {
        s_diff1_count = 0;
        s_diff2_count = 0;
    }
    for (int i = tid; i < 4096; i += 512) {
        ht[i] = 0ULL; 
    }
    __syncthreads();

    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 512;
        uint32_t key = (uint32_t)index1[idx];
        unsigned long long entry = (1ULL << 32) | key;
        uint32_t pos = hash_func(key) & 4095;
        
        while (true) {
            unsigned long long old = atomicCAS(&ht[pos], 0ULL, entry);
            if (old == 0ULL) break; 
            pos = (pos + 1) & 4095; 
        }
    }
    __syncthreads();

    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 512;
        uint32_t key = (uint32_t)index2[idx];
        uint32_t pos = hash_func(key) & 4095;
        bool found = false;
        
        while (true) {
            unsigned long long old = ht[pos];
            if (old == 0ULL) {
                break; 
            }
            if ((uint32_t)old == key && (old >> 32) == 1ULL) {
                unsigned long long expected = (1ULL << 32) | key;
                unsigned long long desired  = (2ULL << 32) | key;
                atomicCAS(&ht[pos], expected, desired);
                found = true;
                break;
            }
            pos = (pos + 1) & 4095;
        }
        
        if (!found) {
            int out_idx = atomicAdd(&s_diff2_count, 1);
            diff2[out_idx] = (int32_t)key;
        }
    }
    __syncthreads();

    for (int i = tid; i < 4096; i += 512) {
        unsigned long long val = ht[i];
        if ((val >> 32) == 1ULL) {
            int out_idx = atomicAdd(&s_diff1_count, 1);
            diff1[out_idx] = (int32_t)(val & 0xFFFFFFFF);
        }
    }
    __syncthreads();

    if (tid == 0) {
        *diff1_count = s_diff1_count;
        *diff2_count = s_diff2_count;
    }
}

// --- 主机测试函数 ---
int main() {
    const int N = 2048;
    const int diff_count_target = 2048; // 设置少数不同元素的数量
    
    std::cout << "Initializing data: " << N << " elements, " 
              << diff_count_target << " differences." << std::endl;

    // 1. 生成测试数据
    std::vector<int32_t> h_index1(N);
    std::vector<int32_t> h_index2(N);
    
    // 前 N - diff_count_target 个元素完全相同
    for (int i = 0; i < N - diff_count_target; ++i) {
        h_index1[i] = i + 1; // 1 到 2000
        h_index2[i] = i + 1;
    }
    
    // 剩下的元素各自独有
    for (int i = 0; i < diff_count_target; ++i) {
        h_index1[N - diff_count_target + i] = 10000 + i; // index1 独有: 10000起
        h_index2[N - diff_count_target + i] = 20000 + i; // index2 独有: 20000起
    }
    
    // 随机打乱两组数组（模拟非排序的无序输入）
    std::mt19937 rng(42);
    std::shuffle(h_index1.begin(), h_index1.end(), rng);
    std::shuffle(h_index2.begin(), h_index2.end(), rng);

    // 2. CPU 参考实现（用于正确性验证）
    std::unordered_set<int32_t> set1(h_index1.begin(), h_index1.end());
    std::unordered_set<int32_t> set2(h_index2.begin(), h_index2.end());
    
    std::vector<int32_t> cpu_diff1;
    std::vector<int32_t> cpu_diff2;
    for (auto val : h_index1) { if (set2.find(val) == set2.end()) cpu_diff1.push_back(val); }
    for (auto val : h_index2) { if (set1.find(val) == set1.end()) cpu_diff2.push_back(val); }
    
    // CPU 结果排序，为了验证
    std::sort(cpu_diff1.begin(), cpu_diff1.end());
    std::sort(cpu_diff2.begin(), cpu_diff2.end());

    // 3. 申请 GPU 内存
    int32_t *d_index1, *d_index2, *d_diff1, *d_diff2;
    int *d_diff1_count, *d_diff2_count;
    
    CUDA_CHECK(cudaMalloc(&d_index1, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_index2, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff1, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff2, N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_diff1_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_diff2_count, sizeof(int)));

    // 拷贝数据至设备
    CUDA_CHECK(cudaMemcpy(d_index1, h_index1.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_index2, h_index2.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 4. 正确性验证（单次执行）
    find_differences_kernel<<<1, 512>>>(d_index1, d_index2, d_diff1, d_diff1_count, d_diff2, d_diff2_count);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    int h_diff1_count = 0, h_diff2_count = 0;
    CUDA_CHECK(cudaMemcpy(&h_diff1_count, d_diff1_count, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_diff2_count, d_diff2_count, sizeof(int), cudaMemcpyDeviceToHost));
    
    std::vector<int32_t> gpu_diff1(h_diff1_count);
    std::vector<int32_t> gpu_diff2(h_diff2_count);
    CUDA_CHECK(cudaMemcpy(gpu_diff1.data(), d_diff1, h_diff1_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_diff2.data(), d_diff2, h_diff2_count * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // 由于 GPU 哈希表的并行性，输出是无序的，需排序后验证
    std::sort(gpu_diff1.begin(), gpu_diff1.end());
    std::sort(gpu_diff2.begin(), gpu_diff2.end());

    bool pass = true;
    if (cpu_diff1 != gpu_diff1 || cpu_diff2 != gpu_diff2) {
        pass = false;
        std::cerr << "Validation FAILED!" << std::endl;
    } else {
        std::cout << "Validation PASSED! Correctly found " << h_diff1_count << " differences." << std::endl;
    }
    assert(pass);

    // 5. 性能测速 (延迟评估)
    // 循环多次取平均以规避 launch overhead 抖动
    const int WARMUP = 1000;
    const int ITERS = 100000;
    
    for(int i=0; i<WARMUP; i++) {
        find_differences_kernel<<<1, 512>>>(d_index1, d_index2, d_diff1, d_diff1_count, d_diff2, d_diff2_count);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERS; ++i) {
        // 注: Kernel内部使用了 shared_memory 的 count，具有良好的幂等性，无需在 host 端每轮重置 count
        find_differences_kernel<<<1, 512>>>(d_index1, d_index2, d_diff1, d_diff1_count, d_diff2, d_diff2_count);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    
    double avg_latency_us = (ms * 1000.0) / ITERS;
    std::cout << "========================================" << std::endl;
    std::cout << "Benchmark iterations : " << ITERS << std::endl;
    std::cout << "Total elapsed time   : " << ms << " ms" << std::endl;
    std::cout << "Avg Kernel Latency   : " << avg_latency_us << " us (microseconds)" << std::endl;
    std::cout << "========================================" << std::endl;

    // 清理
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_index1));
    CUDA_CHECK(cudaFree(d_index2));
    CUDA_CHECK(cudaFree(d_diff1));
    CUDA_CHECK(cudaFree(d_diff2));
    CUDA_CHECK(cudaFree(d_diff1_count));
    CUDA_CHECK(cudaFree(d_diff2_count));

    return 0;
}

// 