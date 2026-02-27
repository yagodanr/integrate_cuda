// integrate.cu  –  CUDA-accelerated 2-D numerical integration
//
// ┌─────────────────────────────────────────────────────────────────────┐
// │  Design overview                                                     │
// │                                                                      │
// │  • Every CUDA thread owns one (i, j) grid point.                    │
// │  • Threads reduce within a warp with __shfl_down_sync               │
// │    (no shared-memory pressure, zero bank-conflict risk).             │
// │  • Warp sums are collected in shared memory and combined by          │
// │    thread 0 of each block using two-sum compensated addition.        │
// │  • Each block atomically accumulates its partial into a global       │
// │    double via a CAS loop.                                            │
// │                                                                      │
// │  Public API (declared in integrate.h)                                │
// │    double integrate_cuda(...)                                        │
// │    std::tuple<...> integrate_parallel_cuda(...)                      │
// └─────────────────────────────────────────────────────────────────────┘
//
// Build (standalone smoke-test):
//   nvcc -O3 -arch=sm_80 -std=c++17 -DTEST_CUDA_MAIN -o test_cuda integrate.cu
//
// Build as relocatable device-code object (link into your main):
//   nvcc -O3 -arch=sm_80 -std=c++17 -dc -o integrate.cu.o integrate.cu
// ──────────────────────────────────────────────────────────────────────

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cfloat>
#include <tuple>
#include <stdexcept>
#include <string>

// ══════════════════════════════════════════════════════════════════════
// 0.  Error-checking macro
// ══════════════════════════════════════════════════════════════════════

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            char _buf[256];                                                \
            snprintf(_buf, sizeof(_buf),                                   \
                     "CUDA error at %s:%d  -  %s",                        \
                     __FILE__, __LINE__, cudaGetErrorString(_e));           \
            throw std::runtime_error(std::string(_buf));                   \
        }                                                                  \
    } while (0)

// ══════════════════════════════════════════════════════════════════════
// 1.  Two-sum helpers  (host and device versions)
// ══════════════════════════════════════════════════════════════════════

// Host version – used inside the iterative refinement loop on the CPU
static inline double host_two_sum(double &error, double a, double b)
{
    double s         = a + b;
    double b_virtual = s - a;
    double a_virtual = s - b_virtual;
    error = (b - b_virtual) + (a - a_virtual);
    return s;
}

// Device version – used inside kernels
__device__ __forceinline__
double d_two_sum(double &error, double a, double b)
{
    double s         = a + b;
    double b_virtual = s - a;
    double a_virtual = s - b_virtual;
    error = (b - b_virtual) + (a - a_virtual);
    return s;
}

// ══════════════════════════════════════════════════════════════════════
// 2.  Device implementations of the four test functions
//     (mirrors functions.h; all __device__, no function pointers needed)
// ══════════════════════════════════════════════════════════════════════

// ── func1 : de Jong fifth function ────────────────────────────────────
__device__
double d_func1(double x, double y)
{
    double sum = 0.0, err_acc = 0.0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            double x1   = fma(-16.0, (double)j, x);
            double x2   = fma(-16.0, (double)i, y);
            double x1p6 = x1 * x1 * x1 * x1 * x1 * x1;
            double x2p6 = x2 * x2 * x2 * x2 * x2 * x2;
            double val  = 1.0 / (fma(5.0, (double)i, (double)j)
                                 + 13.0 + x1p6 + x2p6);
            double err;
            sum     = d_two_sum(err, sum, val);
            err_acc += err;
        }
    }
    sum += err_acc;
    return 1.0 / (sum + 0.002);
}

// ── func2 : Ackley function ────────────────────────────────────────────
__device__
double d_func2(double x, double y)
{
    const double a = 20.0;
    const double b = 0.2;
    const double c = 2.0 * M_PI;
    return -a * exp(-b * sqrt(0.5 * fma(x, x, y * y)))
           - exp(0.5 * (cos(c * x) + cos(c * y)))
           + a + exp(1.0);
}

// ── func3 : Langermann function ────────────────────────────────────────
__device__
double d_func3(double x, double y)
{
    const double a1[5] = {1.0, 2.0, 1.0, 1.0, 5.0};
    const double a2[5] = {4.0, 5.0, 1.0, 2.0, 4.0};
    const double cv[5] = {2.0, 1.0, 4.0, 7.0, 2.0};

    double sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        double dx = x - a1[i];
        double dy = y - a2[i];
        double r  = fma(dx, dx, dy * dy);
        sum -= cv[i] * exp(-r / M_PI) * cos(M_PI * r);
    }
    return sum;
}

// ── func4 : cosine-product function ───────────────────────────────────
__device__
double d_func4(double x, double y)
{
    double sx = 0.0, ex = 0.0;
    double sy = 0.0, ey = 0.0;
    for (int i = 1; i <= 5; ++i) {
        double di   = (double)i;
        double coef = di + 1.0;
        double vx   = di * cos(fma(coef, x, 1.0));
        double vy   = di * cos(fma(coef, y, 1.0));
        double err;
        sx = d_two_sum(err, sx, vx); ex += err;
        sy = d_two_sum(err, sy, vy); ey += err;
    }
    return -(sx + ex) * (sy + ey);
}

// ── Dispatch by 1-based index (matching the CPU code convention) ───────
__device__ __forceinline__
double d_dispatch(int func_idx, double x, double y)
{
    switch (func_idx) {
        case 1:  return d_func1(x, y);
        case 2:  return d_func2(x, y);
        case 3:  return d_func3(x, y);
        case 4:  return d_func4(x, y);
        default: return 0.0;
    }
}

// ══════════════════════════════════════════════════════════════════════
// 3.  Warp-level sum reduction using shuffle intrinsics
// ══════════════════════════════════════════════════════════════════════

__device__ __forceinline__
double warp_reduce_sum(double val)
{
    // Full warp (32 lanes) active mask
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    return val;   // correct result only in lane 0
}

// ══════════════════════════════════════════════════════════════════════
// 4.  Double-precision atomic add via compare-and-swap loop
//     (matches the CPU atomic_add in integrate_parallel.cpp)
// ══════════════════════════════════════════════════════════════════════

__device__ __forceinline__
void atomic_add_double(double *addr, double val)
{
    auto *addr_ull = reinterpret_cast<unsigned long long int *>(addr);
    unsigned long long int old_ull = *addr_ull;
    unsigned long long int assumed;
    do {
        assumed      = old_ull;
        double new_v = __longlong_as_double(assumed) + val;
        old_ull = atomicCAS(addr_ull, assumed, __double_as_longlong(new_v));
    } while (assumed != old_ull);
}

// ══════════════════════════════════════════════════════════════════════
// 5.  Integration kernel
//
//  Block  : (TILE_X, TILE_Y)                 total threads = 256 (8 warps)
//  Grid   : ceil(x_steps/TILE_X) x ceil(y_steps/TILE_Y)
//
//  Thread (i,j) computes:  f(x_i, y_j) * dx * dy   (0 if out of range)
//
//  Reduction path:
//    val (per thread)
//      -> warp_reduce_sum()         [shuffle, no shared mem needed]
//      -> s_warp_sums[warp_id]      [one shared-mem slot per warp]
//      -> thread-0 two-sum reduce   [compensated, avoids catastrophic cancellation]
//      -> atomic_add_double()       [into global d_result]
// ══════════════════════════════════════════════════════════════════════

static constexpr int TILE_X = 16;   // threads per block in X
static constexpr int TILE_Y = 16;   // threads per block in Y
                                    // 16*16 = 256 = 8 warps  (divisible by 32)

__global__
void integrate_kernel(
    int     func_idx,
    double  x_start,
    double  y_start,
    double  x_delta,
    double  y_delta,
    int     x_steps,
    int     y_steps,
    double *d_result        // single zeroed double allocated on device
)
{
    // ── Step 1 : compute per-thread grid-point contribution ──────────
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int j = (int)(blockIdx.y * blockDim.y + threadIdx.y);

    double val = 0.0;
    if (i < x_steps && j < y_steps) {
        const double x = x_start + x_delta * i;
        const double y = y_start + y_delta * j;
        val = d_dispatch(func_idx, x, y) * x_delta * y_delta;
    }

    // ── Step 2 : warp-level reduction ────────────────────────────────
    constexpr int WARPS_PER_BLOCK = (TILE_X * TILE_Y) / 32;

    const int flat_tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int warp_id  = flat_tid >> 5;   // flat_tid / 32
    const int lane     = flat_tid &  31;  // flat_tid % 32

    __shared__ double s_warp_sums[WARPS_PER_BLOCK];

    val = warp_reduce_sum(val);
    if (lane == 0)
        s_warp_sums[warp_id] = val;

    __syncthreads();

    // ── Step 3 : block-level two-sum reduction (thread 0 only) ───────
    if (flat_tid == 0) {
        double block_sum = 0.0;
        double err_acc   = 0.0;
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            double err;
            block_sum = d_two_sum(err, block_sum, s_warp_sums[w]);
            err_acc  += err;
        }
        block_sum += err_acc;

        // ── Step 4 : atomic accumulation into global result ──────────
        atomic_add_double(d_result, block_sum);
    }
}

// ══════════════════════════════════════════════════════════════════════
// 6.  Public host function : integrate_cuda
//     Single kernel launch.
//     Mirrors integrate() / integrate_threaded() from the CPU code.
// ══════════════════════════════════════════════════════════════════════

double integrate_cuda(
    int    func_idx,        // 1-based function index
    double x_start,
    double y_start,
    double x_delta,
    double y_delta,
    int    x_steps,
    int    y_steps
)
{
    double *d_result = nullptr;
    CUDA_CHECK(cudaMalloc(&d_result, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(double)));

    dim3 block(TILE_X, TILE_Y);
    dim3 grid(
        ((unsigned)x_steps + TILE_X - 1) / TILE_X,
        ((unsigned)y_steps + TILE_Y - 1) / TILE_Y
    );

    integrate_kernel<<<grid, block>>>(
        func_idx,
        x_start, y_start,
        x_delta, y_delta,
        x_steps, y_steps,
        d_result
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double result = 0.0;
    CUDA_CHECK(cudaMemcpy(&result, d_result, sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_result));
    return result;
}

// ══════════════════════════════════════════════════════════════════════
// 7.  Public host function : integrate_parallel_cuda
//     Iterative grid-doubling refinement on the GPU.
//     Mirrors integrate_parallel() from integrate_parallel.cpp.
//     Returns { result, abs_diff, rel_diff, iter_count }
// ══════════════════════════════════════════════════════════════════════

std::tuple<double, double, double, int>
integrate_parallel_cuda(
    int    func_idx,
    double x_start, double y_start,
    double x_end,   double y_end,
    int    init_steps_x, int init_steps_y,
    double abs_err,  double rel_err,
    int    max_iter
)
{
    double x_delta = (x_end - x_start) / init_steps_x;
    double y_delta = (y_end - y_start) / init_steps_y;

    // Coarse initial estimate
    double F_k = integrate_cuda(func_idx,
                                x_start, y_start,
                                x_delta, y_delta,
                                init_steps_x, init_steps_y);

    int    steps_x  = init_steps_x;
    int    steps_y  = init_steps_y;
    double abs_diff = DBL_MAX;
    double rel_diff = DBL_MAX;
    int    k        = 1;

    for (; k <= max_iter; ++k) {
        // ── Midpoint-insertion formula (identical to the CPU version) ─
        //
        //  Three shifted sub-grids (same dx/dy/step-count as current level)
        //  fill in the midpoints that double the resolution:
        //
        //   F_{k+1} = (F_k + A + B + C) / 4
        //
        //  where:
        //   A  = integral with x shifted by dx/2
        //   B  = integral with y shifted by dy/2
        //   C  = integral with both x and y shifted by dx/2 and dy/2

        double A = integrate_cuda(func_idx,
                                  x_start + x_delta * 0.5, y_start,
                                  x_delta, y_delta,
                                  steps_x, steps_y);

        double B = integrate_cuda(func_idx,
                                  x_start, y_start + y_delta * 0.5,
                                  x_delta, y_delta,
                                  steps_x, steps_y);

        double C = integrate_cuda(func_idx,
                                  x_start + x_delta * 0.5,
                                  y_start  + y_delta * 0.5,
                                  x_delta, y_delta,
                                  steps_x, steps_y);

        // Compensated sum: F_k + A + B + C
        double err_acc = 0.0, err;
        double F_k1 = F_k;
        F_k1 = host_two_sum(err, F_k1, A); err_acc += err;
        F_k1 = host_two_sum(err, F_k1, B); err_acc += err;
        F_k1 = host_two_sum(err, F_k1, C); err_acc += err;
        F_k1 = (F_k1 + err_acc) / 4.0;

        // Advance to the next (doubled) level
        steps_x *= 2;
        steps_y *= 2;
        x_delta /= 2.0;
        y_delta /= 2.0;

        // Convergence
        abs_diff = std::fabs(F_k1 - F_k);
        rel_diff = abs_diff / std::fabs(F_k1);

        F_k = F_k1;

        if (abs_diff < abs_err && rel_diff < rel_err)
            break;
    }

    return {F_k, abs_diff, rel_diff, k};
}

// ══════════════════════════════════════════════════════════════════════
// 8.  Optional standalone smoke-test
//     Compile with:  nvcc -O3 -arch=sm_80 -std=c++17 \
//                         -DTEST_CUDA_MAIN -o test_cuda integrate.cu
// ══════════════════════════════════════════════════════════════════════

#ifdef TEST_CUDA_MAIN
#include <chrono>
#include <iomanip>
#include <iostream>

int main()
{
    // Integrate func2 (Ackley) over [-5,5] x [-5,5]
    const int    func_idx = 2;
    const double x_start  = -5.0, x_end =  5.0;
    const double y_start  = -5.0, y_end =  5.0;

    // ── Single-shot (1024x1024 grid) ──────────────────────────────
    const int steps = 1024;
    double dx = (x_end - x_start) / steps;
    double dy = (y_end - y_start) / steps;

    auto t0 = std::chrono::high_resolution_clock::now();
    double single = integrate_cuda(func_idx,
                                   x_start, y_start,
                                   dx, dy, steps, steps);
    auto t1 = std::chrono::high_resolution_clock::now();

    std::cout << std::fixed << std::setprecision(10)
              << "Single-shot result : " << single
              << "  ("
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count()
              << " ms)\n";

    // ── Adaptive refinement ────────────────────────────────────────
    auto t2 = std::chrono::high_resolution_clock::now();
    auto [result, abs_diff, rel_diff, iters] =
        integrate_parallel_cuda(func_idx,
                                x_start, y_start, x_end, y_end,
                                /*init=*/128, 128,
                                /*abs_err=*/1e-6, /*rel_err=*/1e-6,
                                /*max_iter=*/20);
    auto t3 = std::chrono::high_resolution_clock::now();

    std::cout << "Adaptive result    : " << result   << "\n"
              << "  abs_diff         : " << abs_diff << "\n"
              << "  rel_diff         : " << rel_diff << "\n"
              << "  iterations       : " << iters    << "\n"
              << "  time             : "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count()
              << " ms\n";

    return 0;
}
#endif // TEST_CUDA_MAIN
