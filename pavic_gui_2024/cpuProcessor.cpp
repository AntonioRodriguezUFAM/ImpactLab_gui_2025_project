// cpuProcessor.cpp

#include "cpuProcessor.h"


cpuProcessor::~cpuProcessor(){

        // --- 8. Free Memory ---
    //std::cout << "Freeing memory..." << std::endl;
    //// Free device memory
    //CUDA_CHECK(cudaFree(d_A.elements));
    //CUDA_CHECK(cudaFree(d_B.elements));
    //CUDA_CHECK(cudaFree(d_C.elements));

    //// Free host memory
    //free(h_A.elements);
    //free(h_B.elements);
    //free(h_C.elements);
    //free(h_C_cpu.elements);

};

void cpuProcessor::cpuapplyBlur(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius) {

};
void cpuProcessor::cpuapplyBlur_a(const unsigned char* h_in, unsigned char* h_out, int width, int height, int channels, int radius) {

};
void cpuProcessor::cpuapplyBW(const unsigned char* inputImage, unsigned char* outputImage, int width, int height, int channels, int radius) {

    // Apply the black and white filter
    for (int i = 0; i < inputImage->Width; i++) {
        for (int j = 0; j < inputImage->Height; j++) {
            Color pixelColor = inputImage->GetPixel(i, j);
            int grayValue = (int)(0.299 * pixelColor.R + 0.587 * pixelColor.G + 0.114 * pixelColor.B);
            outputImage->SetPixel(i, j, Color::FromArgb(grayValue, grayValue, grayValue));
        }
    }

};