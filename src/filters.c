#include "filters.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mkl.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * Crée un noyau vide avec allocation MKL
 */
Kernel* create_kernel(int size) {
    if (size <= 0 || size % 2 == 0) {
        fprintf(stderr, "Erreur: Taille de noyau invalide (%d). Doit être impair et > 0\n", size);
        return NULL;
    }

    Kernel *kernel = (Kernel*)malloc(sizeof(Kernel));
    if (!kernel) {
        fprintf(stderr, "Erreur: Allocation mémoire Kernel échouée\n");
        return NULL;
    }

    kernel->size = size;
    kernel->sigma = 0.0f;
    
    // Allocation alignée pour MKL
    size_t total_size = (size_t)size * size;
    kernel->weights = (float*)mkl_malloc(total_size * sizeof(float), 64);

    if (!kernel->weights) {
        fprintf(stderr, "Erreur: Allocation mémoire weights échouée\n");
        free(kernel);
        return NULL;
    }

    memset(kernel->weights, 0, total_size * sizeof(float));

    return kernel;
}

/**
 * Libère la mémoire d'un noyau
 */
void free_kernel(Kernel *kernel) {
    if (kernel) {
        if (kernel->weights) {
            mkl_free(kernel->weights);
        }
        free(kernel);
    }
}

/**
 * Crée un noyau gaussien 2D
 * Formule: G(x,y) = (1/(2πσ²)) * exp(-(x²+y²)/(2σ²))
 */
Kernel* create_gaussian_kernel(int size, float sigma) {
    Kernel *kernel = create_kernel(size);
    if (!kernel) return NULL;

    kernel->sigma = sigma;
    
    int center = size / 2;
    float sum = 0.0f;
    float sigma_sq = sigma * sigma;
    float coeff = 1.0f / (2.0f * M_PI * sigma_sq);

    // Calculer les poids gaussiens
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            int dx = x - center;
            int dy = y - center;
            float dist_sq = (float)(dx * dx + dy * dy);
            
            float value = coeff * expf(-dist_sq / (2.0f * sigma_sq));
            kernel->weights[y * size + x] = value;
            sum += value;
        }
    }

    // Normalisation (somme = 1.0)
    for (int i = 0; i < size * size; i++) {
        kernel->weights[i] /= sum;
    }

    printf("Noyau gaussien créé: taille=%d, sigma=%.2f\n", size, sigma);

    return kernel;
}

/**
 * Crée un noyau de moyenne (tous les coefficients égaux)
 */
Kernel* create_box_kernel(int size) {
    Kernel *kernel = create_kernel(size);
    if (!kernel) return NULL;

    float value = 1.0f / (float)(size * size);
    
    for (int i = 0; i < size * size; i++) {
        kernel->weights[i] = value;
    }

    printf("Noyau box créé: taille=%d\n", size);

    return kernel;
}

/**
 * Crée un noyau Sobel X (détection de bords verticaux)
 * [-1  0  1]
 * [-2  0  2]
 * [-1  0  1]
 */
Kernel* create_sobel_x_kernel(void) {
    Kernel *kernel = create_kernel(3);
    if (!kernel) return NULL;

    float sobel_x[9] = {
        -1.0f, 0.0f, 1.0f,
        -2.0f, 0.0f, 2.0f,
        -1.0f, 0.0f, 1.0f
    };

    memcpy(kernel->weights, sobel_x, 9 * sizeof(float));

    printf("Noyau Sobel X créé\n");

    return kernel;
}

/**
 * Crée un noyau Sobel Y (détection de bords horizontaux)
 * [-1 -2 -1]
 * [ 0  0  0]
 * [ 1  2  1]
 */
Kernel* create_sobel_y_kernel(void) {
    Kernel *kernel = create_kernel(3);
    if (!kernel) return NULL;

    float sobel_y[9] = {
        -1.0f, -2.0f, -1.0f,
         0.0f,  0.0f,  0.0f,
         1.0f,  2.0f,  1.0f
    };

    memcpy(kernel->weights, sobel_y, 9 * sizeof(float));

    printf("Noyau Sobel Y créé\n");

    return kernel;
}

/**
 * Normalise un noyau (somme = 1.0)
 */
void normalize_kernel(Kernel *kernel) {
    if (!kernel || !kernel->weights) return;

    float sum = 0.0f;
    int total = kernel->size * kernel->size;

    for (int i = 0; i < total; i++) {
        sum += kernel->weights[i];
    }

    if (sum > 0.0f) {
        for (int i = 0; i < total; i++) {
            kernel->weights[i] /= sum;
        }
    }
}

/**
 * Affiche un noyau (debug)
 */
void print_kernel(const Kernel *kernel) {
    if (!kernel || !kernel->weights) {
        printf("Noyau NULL\n");
        return;
    }

    printf("Noyau %dx%d:\n", kernel->size, kernel->size);
    for (int y = 0; y < kernel->size; y++) {
        for (int x = 0; x < kernel->size; x++) {
            printf("%8.4f ", kernel->weights[y * kernel->size + x]);
        }
        printf("\n");
    }
    printf("\n");
}

/**
 * Convolution spatiale naïve (méthode directe, très lente)
 * À utiliser uniquement pour tests ou validation
 */
ImageFloat* convolve_spatial(const ImageFloat *img, const Kernel *kernel) {
    if (!img || !img->data || !kernel || !kernel->weights) {
        fprintf(stderr, "Erreur: Image ou noyau invalide\n");
        return NULL;
    }

    // Créer l'image de sortie
    ImageFloat *output = create_image_float(img->width, img->height, img->channels);
    if (!output) return NULL;

    int half_size = kernel->size / 2;
    size_t pixels_per_channel = (size_t)img->width * img->height;

    printf("Convolution spatiale: %dx%d avec noyau %dx%d...\n",
           img->width, img->height, kernel->size, kernel->size);

    // Pour chaque canal
    for (int c = 0; c < img->channels; c++) {
        const float *src = img->data + c * pixels_per_channel;
        float *dst = output->data + c * pixels_per_channel;

        // Pour chaque pixel
        for (int y = 0; y < img->height; y++) {
            for (int x = 0; x < img->width; x++) {
                float sum = 0.0f;

                // Appliquer le noyau
                for (int ky = 0; ky < kernel->size; ky++) {
                    for (int kx = 0; kx < kernel->size; kx++) {
                        int img_y = y + ky - half_size;
                        int img_x = x + kx - half_size;

                        // Gestion des bords (clamp)
                        if (img_y < 0) img_y = 0;
                        if (img_y >= img->height) img_y = img->height - 1;
                        if (img_x < 0) img_x = 0;
                        if (img_x >= img->width) img_x = img->width - 1;

                        float pixel_val = src[img_y * img->width + img_x];
                        float kernel_val = kernel->weights[ky * kernel->size + kx];
                        
                        sum += pixel_val * kernel_val;
                    }
                }

                dst[y * img->width + x] = sum;
            }
        }
    }

    printf("Convolution terminée\n");

    return output;
}

/**
 * Applique un filtre gaussien
 * Utilise la convolution spatiale (version simple)
 * TODO: Optimiser avec FFT ou convolution séparable
 */
ImageFloat* gaussian_filter(const ImageFloat *img, int kernel_size, float sigma) {
    if (!img || !img->data) {
        fprintf(stderr, "Erreur: Image invalide\n");
        return NULL;
    }

    printf("Application du filtre gaussien: kernel=%d, sigma=%.2f\n", 
           kernel_size, sigma);

    // Créer le noyau gaussien
    Kernel *kernel = create_gaussian_kernel(kernel_size, sigma);
    if (!kernel) return NULL;

    // Appliquer la convolution
    ImageFloat *filtered = convolve_spatial(img, kernel);

    // Clipper les valeurs
    if (filtered) {
        clip_values(filtered, 0.0f, 255.0f);
    }

    free_kernel(kernel);

    return filtered;
}

/**
 * Applique un filtre de moyenne (box filter)
 */
ImageFloat* box_filter(const ImageFloat *img, int kernel_size) {
    if (!img || !img->data) {
        fprintf(stderr, "Erreur: Image invalide\n");
        return NULL;
    }

    printf("Application du filtre box: kernel=%d\n", kernel_size);

    // Créer le noyau box
    Kernel *kernel = create_box_kernel(kernel_size);
    if (!kernel) return NULL;

    // Appliquer la convolution
    ImageFloat *filtered = convolve_spatial(img, kernel);

    // Clipper les valeurs
    if (filtered) {
        clip_values(filtered, 0.0f, 255.0f);
    }

    free_kernel(kernel);

    return filtered;
}