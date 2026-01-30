#include "io.h"
#include "image.h"
#include "filters.h"

int main() {
    // Charger
    int w, h, c;
    unsigned char *data = load_image("data/input/UNSTIM-noisedimage.png", &w, &h, &c);
    
    // Convertir
    ImageFloat *img = interleaved_to_planar(data, w, h, c);
    stbi_image_free(data);
    
    // Filtrer
    ImageFloat *denoised = gaussian_filter(img, 5, 1.5f);
    
    // Sauvegarder
    unsigned char *out = planar_to_interleaved(denoised);
    save_image_png("data/output/UNSTIM-denoised.png", out, w, h, c);

    ImageFloat *denoised2 = box_filter(img, 3);
    out = planar_to_interleaved(denoised2);
    save_image_png("data/output/UNSTIM-boxfiltered.png", out, w, h, c);

    free_image_float(denoised);
    free_image_float(denoised2);
    free_image_float(img);
    
    return 0;
}