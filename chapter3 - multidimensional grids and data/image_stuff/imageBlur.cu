#include <vector>
#include <cstdint>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <string>
constexpr int CHANNELS = 3;
__global__ void blurImageKernel(uint8_t *p_in, uint8_t *p_out, int height, int width, int blur_factor)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height)
    {
        for (int ch = 0; ch < CHANNELS; ch++)
        {
            int sum = 0;
            int count = 0;

            for (int blurCol = -blur_factor; blurCol < blur_factor + 1; blurCol++)
            {
                for (int blurRow = -blur_factor; blurRow < blur_factor + 1; blurRow++)
                {
                    int curRow = row + blurRow;
                    int curCol = col + blurCol;
                    if (curRow >= 0 && curRow < height && curCol >= 0 && curCol < width)
                    {
                        sum += p_in[(curRow * width + curCol) * CHANNELS + ch];
                        count++;
                    }
                }
            }
            p_out[(row * width + col) * CHANNELS + ch] = sum / count;
        }
    }
}

void blurImage(const std::vector<uint8_t> &input_image, std::vector<uint8_t> &output_image, int height, int width, int blur_factor)
{
    uint8_t *p_in = nullptr;
    uint8_t *p_out = nullptr;
    size_t bytes = height * width * CHANNELS * sizeof(uint8_t);
    cudaMalloc(&p_in, bytes);
    cudaMalloc(&p_out, bytes);
    cudaMemcpy(p_in, input_image.data(), bytes, cudaMemcpyHostToDevice);

    // kernel stuff
    dim3 blockDim{16, 16, 1};
    const unsigned int n_block_x = (width + 16 - 1) / 16;
    const unsigned int n_block_y = (height + 16 - 1) / 16;
    dim3 blockGrid{n_block_x, n_block_y, 1};
    blurImageKernel<<<blockGrid, blockDim>>>(p_in, p_out, height, width, blur_factor);
    // kernel stuff
    cudaMemcpy(output_image.data(), p_out, bytes, cudaMemcpyDeviceToHost);
    cudaFree(p_in);
    cudaFree(p_out);
}

int main(int argc, char **argv)
{

    const std::string image_path = (argc > 1) ? argv[1] : "../frunchie.jpg";
    const std::string output_path = (argc > 2) ? argv[2] : "../frunchie_blurred.png";
    const int blur_factor = (argc > 3) ? std::stoi(argv[3]) : 10;
    int width = 0, height = 0, channels_in_file = 0;
    uint8_t *pixels = stbi_load(image_path.c_str(), &width, &height, &channels_in_file, CHANNELS);
    if (pixels == nullptr)
    {
        fprintf(stderr, "failed to load image: %s\n", stbi_failure_reason());
        return 1;
    }

    std::vector<uint8_t> inputImage(pixels, pixels + width * height * CHANNELS);
    stbi_image_free(pixels);
    std::vector<uint8_t> blurredImage(inputImage.size());

    blurImage(inputImage, blurredImage, height, width, blur_factor);

    stbi_write_png(output_path.c_str(), width, height, CHANNELS, blurredImage.data(), width * CHANNELS);
}