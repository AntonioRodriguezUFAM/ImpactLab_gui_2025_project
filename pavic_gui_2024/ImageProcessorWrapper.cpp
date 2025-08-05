// ImageProcessorWrapper.cpp
#include "ImageProcessorWrapper.h"
#include <opencv2/opencv.hpp> // For drawing the histogram

// Using declarations for .NET types
using namespace System::Drawing;
using namespace System::Drawing::Imaging;
using namespace System::Runtime::InteropServices;

Bitmap^ ImageProcessorWrapper::ApplyBlurToBitmap(Bitmap^ inputBitmap, int radius) {
    // 1. Lock the input bitmap to get a raw pointer to its data
    Rectangle rect = Rectangle(0, 0, inputBitmap->Width, inputBitmap->Height);
    BitmapData^ bmpData = inputBitmap->LockBits(rect, ImageLockMode::ReadOnly, inputBitmap->PixelFormat);

    // Check pixel format - CUDA kernel expects RGB or RGBA
    int channels = Bitmap::GetPixelFormatSize(bmpData->PixelFormat) / 8;
    if (channels < 3) {
        inputBitmap->UnlockBits(bmpData);
        throw gcnew System::Exception("Input image must be 24-bit or 32-bit color.");
    }

    // Get a pointer to the raw pixel data
    unsigned char* h_in = (unsigned char*)bmpData->Scan0.ToPointer();
    int width = bmpData->Width;
    int height = bmpData->Height;
    size_t img_size = width * height * channels;

    // 2. Allocate memory for the output
    unsigned char* h_out = new unsigned char[img_size];

    // 3. Call the native CUDA function
    nativeProcessor->applyBlur(h_in, h_out, width, height, channels, radius);

    // 4. Unlock the input bitmap
    inputBitmap->UnlockBits(bmpData);

    // 5. Create a new .NET Bitmap from the blurred output data
    Bitmap^ outputBitmap = gcnew Bitmap(width, height, bmpData->PixelFormat);
    BitmapData^ outBmpData = outputBitmap->LockBits(rect, ImageLockMode::WriteOnly, outputBitmap->PixelFormat);

    // Copy the blurred data into the new bitmap
    memcpy(outBmpData->Scan0.ToPointer(), h_out, img_size);

    outputBitmap->UnlockBits(outBmpData);

    // 6. Clean up the native output buffer
    delete[] h_out;

    return outputBitmap;
}