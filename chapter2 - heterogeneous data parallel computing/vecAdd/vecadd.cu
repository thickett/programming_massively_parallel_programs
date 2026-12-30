
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#define CHECK(call)                                                                                                 \
    do                                                                                                              \
    {                                                                                                               \
        cudaError_t err_ = (call);                                                                                  \
        if (err_ != cudaSuccess)                                                                                    \
        {                                                                                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n in %s\n", __FILE__, __LINE__, cudaGetErrorString(err_), #call); \
            exit(EXIT_FAILURE);                                                                                     \
        }                                                                                                           \
    } while (0)

__global__ void vecAddKernel(float *a, float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}
using BenchFn = float (*)(int);
struct Method
{
    const char *name;
    BenchFn method;
};

float timeKernel(float *a, float *b, float *c, int n, int warmup = 5, int reps = 20)
{

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    int block_size = 256;
    int n_blocks = (n + block_size - 1) / block_size;
    for (int i = 0; i < warmup; i++)
    {

        vecAddKernel<<<n_blocks, block_size>>>(a, b, c, n);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    float best_ms = 1e30f;
    for (int i = 0; i < reps; i++)
    {
        CHECK(cudaEventRecord(start));
        vecAddKernel<<<n_blocks, block_size>>>(a, b, c, n);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        best_ms = std::min(best_ms, ms);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return best_ms;
}

void initInputs(float *a, float *b, int n)
{
    for (int i = 0; i < n; i++)
    {
        a[i] = 1.0f;
        b[i] = 2.0f;
    }
}
bool checkResults(const float *c, int n)
{
    for (int i = 0; i < n; i++)
    {
        if (c[i] != 3.0f)
        {
            fprintf(stderr, "FAIL: c[%d] = %f, expected 3.0\n", i, c[i]);
            return false;
        }
    }
    printf("SUCCESS: all %d results correct\n", n);
    return true;
}

bool vecAdd(int n)
{
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n, 1.0f);
    std::vector<float> b(n, 2.0f);
    std::vector<float> c(n);

    float *a_d = nullptr;
    float *b_d = nullptr;
    float *c_d = nullptr;

    // move data to device DRAM
    CHECK(cudaMalloc(&a_d, bytes));
    CHECK(cudaMalloc(&b_d, bytes));
    CHECK(cudaMalloc(&c_d, bytes));

    CHECK(cudaMemcpy(a_d, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b_d, b.data(), bytes, cudaMemcpyHostToDevice));

    // setup shape of kernel launch
    const int block_size = 256;
    const int n_blocks = (n + block_size - 1) / block_size;

    vecAddKernel<<<n_blocks, block_size>>>(a_d, b_d, c_d, n);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(c.data(), c_d, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    bool result = checkResults(c.data(), n);
    CHECK(cudaFree(a_d));
    CHECK(cudaFree(b_d));
    CHECK(cudaFree(c_d));
    return result;
}
float benchVecAdd(int n)
{
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n, 1.0f);
    std::vector<float> b(n, 2.0f);
    std::vector<float> c(n);

    float *a_d = nullptr;
    float *b_d = nullptr;
    float *c_d = nullptr;

    // move data to device DRAM
    CHECK(cudaMalloc(&a_d, bytes));
    CHECK(cudaMalloc(&b_d, bytes));
    CHECK(cudaMalloc(&c_d, bytes));

    CHECK(cudaMemcpy(a_d, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b_d, b.data(), bytes, cudaMemcpyHostToDevice));

    float ms = timeKernel(a_d, b_d, c_d, n);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(c.data(), c_d, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    float ok = checkResults(c.data(), n);
    CHECK(cudaFree(a_d));
    CHECK(cudaFree(b_d));
    CHECK(cudaFree(c_d));
    return ok ? ms : -1.0f;
}

bool vecAddManaged(int n)
{
    const size_t bytes = n * sizeof(float);
    float *a = nullptr;
    float *b = nullptr;
    float *c = nullptr;
    CHECK(cudaMallocManaged(&a, bytes));
    CHECK(cudaMallocManaged(&b, bytes));
    CHECK(cudaMallocManaged(&c, bytes));
    initInputs(a, b, n);

    const int block_size = 256;
    const int n_blocks = (n + block_size - 1) / block_size;

    vecAddKernel<<<n_blocks, block_size>>>(a, b, c, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    bool result = checkResults(c, n);
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
    return result;
}
float benchVecAddManaged(int n)
{
    const size_t bytes = n * sizeof(float);
    float *a = nullptr;
    float *b = nullptr;
    float *c = nullptr;
    CHECK(cudaMallocManaged(&a, bytes));
    CHECK(cudaMallocManaged(&b, bytes));
    CHECK(cudaMallocManaged(&c, bytes));
    initInputs(a, b, n);

    float ms = timeKernel(a, b, c, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    float ok = checkResults(c, n);
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
    return ok ? ms : -1.0f;
}

int main(int argc, char **argv)
{
    // usage: ./vecadd [explicit|managed|bench] [n]
    const std::string method = (argc > 1) ? argv[1] : "explicit";
    const int n = (argc > 2) ? std::stoi(argv[2]) : 10000;

    const Method methods[] = {
        {"explicit", benchVecAdd},
        {"managed", benchVecAddManaged},
    };

    bool ok = true;
    if (method == "explicit")
    {
        ok = vecAdd(n);
    }
    else if (method == "managed")
    {
        ok = vecAddManaged(n);
    }
    else if (method == "bench")
    {
        for (const Method &m : methods)
        {
            const float ms = m.method(n);
            if (ms < 0)
            {
                ok = false;
            }
            printf("'%s' best run time: %f\n", m.name, ms);
            const double bandwidth = (n * sizeof(float) * 3 * 1e-9) / (ms * 1e-3);
            printf("'%s' best run bandwidth: %f GB/s\n", m.name, bandwidth);
        }
    }
    else
    {
        fprintf(stderr, "unknown method '%s'\nusage: %s [explicit|managed|bench] [n]\n", method.c_str(), argv[0]);
        return 1;
    }
    return ok ? 0 : 1;
}