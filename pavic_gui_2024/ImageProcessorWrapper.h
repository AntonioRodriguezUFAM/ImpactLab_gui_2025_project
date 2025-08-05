// ImageProcessorWrapper.h

#pragma once

// Include the native processor header
#include "CudaProcessor.h" 
#include <msclr/gcroot.h>

// Forward declare the native class to speed up compilation
class CudaProcessor;

public ref class ImageProcessorWrapper {
public:
    // Constructor creates the native object
    ImageProcessorWrapper() {
        // Use a pointer to the native class
        nativeProcessor = new CudaProcessor();
    }

    // Destructor cleans up the native object
    ~ImageProcessorWrapper() {
        delete nativeProcessor;
    }

    // This is the main method your Form will call
    System::Drawing::Bitmap^ ApplyBlurToBitmap(System::Drawing::Bitmap^ inputBitmap, int radius);

    // Method to generate a histogram image
    System::Drawing::Bitmap^ GenerateHistogramImage(System::Drawing::Bitmap^ inputBitmap);

protected:
    // Finalizer for garbage collection
    !ImageProcessorWrapper() {
        delete nativeProcessor;
    }

private:
    CudaProcessor* nativeProcessor; // Pointer to our native C++ object
};