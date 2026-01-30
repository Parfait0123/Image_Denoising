#include "io.h"
#include "image.h"
#include "filters.h"

int main() {
    // Charger
    int w, h, c;
    unsigned char *data = load_image("data/input/test1.jpeg", &w, &h, &c);
    
    // Convertir
    ImageFloat *img = interleaved_to_planar(data, w, h, c);
    stbi_image_free(data);
    
    // Filtrer
    ImageFloat *denoised = gaussian_filter(img, 5, 1.5f);
    
    // Sauvegarder
    unsigned char *out = planar_to_interleaved(denoised);
    save_image_png("data/output/test1.png", out, w, h, c);


// Méthode 1: FFT (plus coûteuse)
    Kernel *k = create_gaussian_kernel(7, 2.0f);
    ImageFloat *result_fft = convolve_fft(img, k);
    // Sauvegarder le résultat FFT
    unsigned char *out_fft = planar_to_interleaved(result_fft);
    save_image_png("data/output/test1_fft.png", out_fft, w, h, c);
    free(out_fft);
    free_kernel(k);
    
    // Méthode 2: Séparable (bon compromis)
    float *k1d = create_gaussian_kernel_1d(7, 2.0f);
    ImageFloat *result_sep = convolve_separable(img, k1d, 7);
    // Sauvegarder le résultat Séparable
    unsigned char *out_sep = planar_to_interleaved(result_sep);
    save_image_png("data/output/test1_sep.png", out_sep, w, h, c);
    free(out_sep);
    mkl_free(k1d);
    
    // Nettoyer
    free(out);
    free_image_float(denoised);
    free_image_float(img);
    free_image_float(result_fft);
    free_image_float(result_sep);
    
    return 0;
}