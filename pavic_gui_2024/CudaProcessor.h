// CudaProcessor.h

#pragma once
#include <vector>

// Forward declare the kernel to avoid including cuda_runtime.h in the header
struct cudaGraphicsResource;


class CudaProcessor {
public:
    CudaProcessor();
    ~CudaProcessor();

    // Processes an image from raw pixel data
    void applyBlur(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius);
    void applyBlur_a(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius);
    void applyBlur_b(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius);
    // Calculates a histogram for one channel
    std::vector<int> calculateHistogram(const unsigned char* h_img, int width, int height, int channels, int channel_idx);

private:
    // Helper for CUDA error checking
    void checkCudaError(cudaError_t err, const char* file, int line);
};