#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <vector>
#include <algorithm>
#include <cstdint>
#include <random>

__global__ void colourtoGrayScaleKernel(u_int8_t *p_in, u_int8_t *p_out, int height, int width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < height && col < width)
    {

        int grayOffset = row * width + col;
        // assuming we have 3 channels here.
        // we can just multiply by n channels, were essentially stretching out the image 3x, so each channel has its own space.
        // same concept as Q2 in chapter 2 exercises.
        int rgbOffset = grayOffset * 3;
        int r = p_in[rgbOffset];
        int g = p_in[rgbOffset + 1];
        int b = p_in[rgbOffset + 2];

        p_out[grayOffset] = 0.21f * r + 0.71f * g + 0.07f * b;
    }
}

void colourtoGrayScale(const std::vector<uint8_t> &colouredImage, std::vector<uint8_t> &blackandWhiteImage, int height, int width)
{
    u_int8_t *p_in = nullptr;
    u_int8_t *p_out = nullptr;
    const size_t bytes = height * width * sizeof(uint8_t);

    cudaMalloc(&p_in, bytes * 3);
    cudaMalloc(&p_out, bytes);

    cudaMemcpy(p_in, colouredImage.data(), bytes * 3, cudaMemcpyHostToDevice);
    // (x=width, y=height, z=1)
    dim3 blockDim{16, 16, 1};
    const unsigned int n_block_x = (width + 16 - 1) / 16;
    const unsigned int n_block_y = (height + 16 - 1) / 16;
    dim3 blockGrid{n_block_x, n_block_y, 1};
    colourtoGrayScaleKernel<<<blockGrid, blockDim>>>(p_in, p_out, height, width);
    cudaMemcpy(blackandWhiteImage.data(), p_out, bytes, cudaMemcpyDeviceToHost);
    cudaFree(p_in);
    cudaFree(p_out);
}

int main()
{
    int height = 64;
    int width = 64;

    std::vector<uint8_t> colouredImage(height * width * 3);
    std::vector<uint8_t> blackAndWhiteImage(height * width);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    std::generate(colouredImage.begin(), colouredImage.end(), [&]()
                  { return dist(rng); });

    colourtoGrayScale(colouredImage, blackAndWhiteImage, height, width);

    stbi_write_png("colour.png", width, height, 3, colouredImage.data(), width * 3);
    stbi_write_png("blackandwhite.png", width, height, 1, blackAndWhiteImage.data(), width);
    return 0;
}