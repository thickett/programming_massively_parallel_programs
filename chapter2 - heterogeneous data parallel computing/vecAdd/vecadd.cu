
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

bool vecAdd(int n, size_t bytes)
{
    std::vector<float> a(n, 1.0f);
    std::vector<float> b(n, 2.0f);
    std::vector<float> c(n);

    float *a_d = nullptr;
    float *b_d = nullptr;
    float *c_d = nullptr;

    // move data to device DRAM, manged move so dont have to remember to free (just like with using std::vector vs float* and manually allocating size)
    CHECK(cudaMalloc(&a_d, bytes));
    CHECK(cudaMalloc(&b_d, bytes));
    CHECK(cudaMalloc(&c_d, bytes));

    CHECK(cudaMemcpy(a_d, a.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b_d, b.data(), bytes, cudaMemcpyHostToDevice));

    // setup shape of kernel launch
    const int block_size = 256;
    const int n_blocks = (n + block_size - 1) / block_size;

    vecAddKernel<<<n_blocks, block_size>>>(a_d, b_d, c_d, n);

    CHECK(cudaMemcpy(c.data(), c_d, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    bool result = checkResults(c.data(), n);
    CHECK(cudaFree(a_d));
    CHECK(cudaFree(b_d));
    CHECK(cudaFree(c_d));
    return result;
}
// resource acquistion is initilisation -> self managed cudamalloc, similar to with block.
bool vecAddManaged(int n, size_t bytes)
{

    float *a = nullptr;
    float *b = nullptr;
    float *c = nullptr;
    initInputs(a, b, n);
    CHECK(cudaMallocManaged(&a, bytes));
    CHECK(cudaMallocManaged(&b, bytes));
    CHECK(cudaMallocManaged(&c, bytes));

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

int main(int argc, char **argv)
{
    // usage: ./vecadd [explicit|managed] [n]
    const std::string method = (argc > 1) ? argv[1] : "explicit";
    const int n = (argc > 2) ? std::stoi(argv[2]) : 10000;
    const size_t bytes = n * sizeof(float);
    bool ok;
    if (method == "explicit")
    {
        ok = vecAdd(n, bytes);
    }
    else if (method == "managed")
    {
        ok = vecAddManaged(n, bytes);
    }
    else
    {
        fprintf(stderr, "unknown methood '%s'\nusage: %s [explicit|managed] [n]\n", method.c_str(), argv[0]);
        return 1;
    }
    return ok ? 0 : 1;
}