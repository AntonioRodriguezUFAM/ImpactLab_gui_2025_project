// CudaProcessor.cu
#include "CudaProcessor.h"
#include <iostream>
#include <vector>

// =================================================================================
// CUDA KERNELS
// These functions run in parallel on the GPU.
// =================================================================================

/**
 * @brief CUDA Kernel for a Box Blur filter.
 * Each GPU thread processes one pixel of the output image.
 */
__global__ void blurKernel(const unsigned char* in, unsigned char* out, int width, int height, int channels, int radius) {
    // Calculate the global (x, y) coordinates of the pixel for this thread
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary check: ensure the thread is within the image dimensions
    if (col < width && row < height) {
        float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
        int pixel_count = 0;

        // Iterate over the neighborhood defined by the blur radius
        for (int y = -radius; y <= radius; ++y) {
            for (int x = -radius; x <= radius; ++x) {
                int current_row = row + y;
                int current_col = col + x;

                // Boundary check for the neighboring pixels
                if (current_row >= 0 && current_row < height && current_col >= 0 && current_col < width) {
                    int idx = (current_row * width + current_col) * channels;
                    r_acc += in[idx + 0];
                    g_acc += in[idx + 1];
                    b_acc += in[idx + 2];
                    pixel_count++;
                }
            }
        }

        // Calculate the average color and write to output
        int out_idx = (row * width + col) * channels;
        out[out_idx + 0] = static_cast<unsigned char>(r_acc / pixel_count);
        out[out_idx + 1] = static_cast<unsigned char>(g_acc / pixel_count);
        out[out_idx + 2] = static_cast<unsigned char>(b_acc / pixel_count);

        if (channels == 4) {
            out[out_idx + 3] = in[out_idx + 3]; // Copy alpha channel
        }
    }
}

/**
 * @brief CUDA Kernel that applies different filters to different image quadrants.
 * - Top-Left: Sepia filter
 * - Bottom-Right: Black & White (Grayscale) filter
 * - Other quadrants: Unchanged
 */
__global__ void mixedFilterKernel(const unsigned char* in, unsigned char* out, int width, int height, int channels) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int idx = (row * width + col) * channels;

        float r_in = in[idx + 0];
        float g_in = in[idx + 1];
        float b_in = in[idx + 2];

        float r_out, g_out, b_out;

        // Apply a different filter based on the pixel's quadrant
        if (col < width / 2 && row < height / 2) {
            // Top-Left Quadrant: Apply Sepia Filter
            r_out = 0.393f * r_in + 0.769f * g_in + 0.189f * b_in;
            g_out = 0.349f * r_in + 0.686f * g_in + 0.168f * b_in;
            b_out = 0.272f * r_in + 0.534f * g_in + 0.131f * b_in;
        }
        else if (col >= width / 2 && row >= height / 2) {
            // Bottom-Right Quadrant: Apply Black & White (Grayscale) Filter
            float gray = 0.299f * r_in + 0.587f * g_in + 0.114f * b_in;
            r_out = gray;
            g_out = gray;
            b_out = gray;
        }
        else {
            // Other Quadrants: Just copy the original pixel
            r_out = r_in;
            g_out = g_in;
            b_out = b_in;
        }

        // Write the clamped result to the output buffer
        out[idx + 0] = static_cast<unsigned char>(min(255.0f, r_out));
        out[idx + 1] = static_cast<unsigned char>(min(255.0f, g_out));
        out[idx + 2] = static_cast<unsigned char>(min(255.0f, b_out));

        if (channels == 4) {
            out[idx + 3] = in[idx + 3]; // Copy alpha channel
        }
    }
}


// =================================================================================
// CudaProcessor CLASS IMPLEMENTATION
// These functions run on the CPU and manage the CUDA operations.
// =================================================================================

CudaProcessor::CudaProcessor() {
    // Constructor can be used to initialize CUDA device, etc.
    // For now, it's empty.
}

CudaProcessor::~CudaProcessor() {
    // Destructor can be used to clean up CUDA resources.
    // We call cudaDeviceReset() to be safe.
    cudaDeviceReset();
}

// Helper function to wrap CUDA API calls and check for errors
void CudaProcessor::checkCudaError(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error in " << file << " at line " << line
            << ": " << cudaGetErrorString(err) << std::endl;
        // In a real app, you might throw an exception instead of exiting
        exit(EXIT_FAILURE);
    }
}

// Macro to make error checking cleaner
#define CUDA_CHECK(err) checkCudaError(err, __FILE__, __LINE__)

void CudaProcessor::applyBlur(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius) {
    size_t img_size = static_cast<size_t>(width) * height * channels;
    unsigned char* d_in = nullptr;
    unsigned char* d_out = nullptr;

    // 1. Allocate memory on the GPU
    CUDA_CHECK(cudaMalloc(&d_in, img_size));
    CUDA_CHECK(cudaMalloc(&d_out, img_size));

    // 2. Copy image data from CPU (host) to GPU (device)
    CUDA_CHECK(cudaMemcpy(d_in, h_in, img_size, cudaMemcpyHostToDevice));

    // 3. Configure and launch the kernel
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);
    blurKernel << <gridDim, blockDim >> > (d_in, d_out, width, height, channels, radius);

    // Check for any errors that occurred during kernel execution
    CUDA_CHECK(cudaGetLastError());
    // Wait for the GPU to finish its work
    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. Copy the processed image data back from GPU to CPU
    CUDA_CHECK(cudaMemcpy(h_out, d_out, img_size, cudaMemcpyDeviceToHost));

    // 5. Free GPU memory
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

void CudaProcessor::applyMixedFilter(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels) {
    size_t img_size = static_cast<size_t>(width) * height * channels;
    unsigned char* d_in = nullptr;
    unsigned char* d_out = nullptr;

    // 1. Allocate memory on the GPU
    CUDA_CHECK(cudaMalloc(&d_in, img_size));
    CUDA_CHECK(cudaMalloc(&d_out, img_size));

    // 2. Copy image data from CPU (host) to GPU (device)
    CUDA_CHECK(cudaMemcpy(d_in, h_in, img_size, cudaMemcpyHostToDevice));

    // 3. Configure and launch the kernel
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);
    mixedFilterKernel << <gridDim, blockDim >> > (d_in, d_out, width, height, channels);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. Copy the processed image data back from GPU to CPU
    CUDA_CHECK(cudaMemcpy(h_out, d_out, img_size, cudaMemcpyDeviceToHost));

    // 5. Free GPU memory
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

// This is a CPU-based function. It does not use CUDA.
std::vector<int> CudaProcessor::calculateHistogram(const unsigned char* h_img, int width, int height, int channels, int channel_idx) {
    std::vector<int> histogram(256, 0);
    if (channel_idx >= channels) {
        return histogram; // Return empty if channel is invalid
    }

    for (int i = 0; i < width * height; ++i) {
        int value = h_img[i * channels + channel_idx];
        histogram[value]++;
    }
    return histogram;
}