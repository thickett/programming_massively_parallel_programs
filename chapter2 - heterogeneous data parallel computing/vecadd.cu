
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

void vecAdd(float *a, float *b, float *c, int n)
{
    const size_t bytes = n * sizeof(float);
    float *a_d = nullptr;
    float *b_d = nullptr;
    float *c_d = nullptr;

    // move data to device DRAM, manged move so dont have to remember to free (just like with using std::vector vs float* and manually allocating size)
    CHECK(cudaMalloc(&a_d, bytes));
    CHECK(cudaMalloc(&b_d, bytes));
    CHECK(cudaMalloc(&c_d, bytes));

    CHECK(cudaMemcpy(a_d, a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b_d, b, bytes, cudaMemcpyHostToDevice));

    // setup shape of kernel launch
    const int block_size = 256;
    const int n_blocks = (n + block_size - 1) / block_size;

    vecAddKernel<<<n_blocks, block_size>>>(a_d, b_d, c_d, n);

    CHECK(cudaMemcpy(c, c_d, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaFree(a_d));
    CHECK(cudaFree(b_d));
    CHECK(cudaFree(c_d));
}
// resource acquistion is initilisation -> self managed cudamalloc, similar to with block.
void vecAddManaged(float *a, float *b, float *c, int n)
{

    const size_t bytes = n * sizeof(float);
    float *a_g = nullptr;
    float *b_g = nullptr;
    float *c_g = nullptr;
    CHECK(cudaMallocManaged(&a_g, bytes));
    CHECK(cudaMallocManaged(&b_g, bytes));
    CHECK(cudaMallocManaged(&c_g, bytes));

    const int block_size = 256;
    const int n_blocks = (n + block_size - 1) / block_size;

    vecAddKernel<<<n_blocks, block_size>>>(a_g, b_g, c_g, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

int main(int argc, char **argv)
{
    // usage: ./vecadd [explicit|managed] [n]
    const std::string method = (argc > 1) ? argv[1] : "explicit";
    const int n = (argc > 2) ? std::stoi(argv[2]) : 10000;
    std::vector<float> a(n, 1.0f);
    std::vector<float> b(n, 2.0f);
    std::vector<float> c(n);
    if (method == "explicit")
    {
        vecAdd(a.data(), b.data(), c.data(), n);
    }
    else if (method == "managed")
    {
        vecAddManaged(a.data(), b.data(), c.data(), n);
    }
    else
    {
        fprintf(stderr, "unknown methood '%s'\nusage: %s [explicit|managed] [n]\n", method.c_str(), argv[0]);
        return 1;
    }

    return 0;
}