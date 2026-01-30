#include "mkl_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mkl.h>
#include <mkl_dfti.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * Initialise MKL avec le nombre de threads
 */
void mkl_init(int num_threads) {
    if (num_threads > 0) {
        mkl_set_num_threads(num_threads);
    }
    
    printf("MKL initialisé avec %d threads\n", mkl_get_max_threads());
}

/**
 * Affiche les informations MKL
 */
void mkl_print_info(void) {
    printf("=== Configuration MKL ===\n");
    printf("Threads max: %d\n", mkl_get_max_threads());
    printf("Dynamic threads: %d\n", mkl_get_dynamic());
    printf("\n");
}

/**
 * Crée un noyau gaussien 1D
 */
float* create_gaussian_kernel_1d(int size, float sigma) {
    if (size <= 0 || size % 2 == 0) {
        fprintf(stderr, "Erreur: Taille de noyau invalide\n");
        return NULL;
    }

    float *kernel = (float*)mkl_malloc(size * sizeof(float), 64);
    if (!kernel) {
        fprintf(stderr, "Erreur: Allocation noyau 1D échouée\n");
        return NULL;
    }

    int center = size / 2;
    float sum = 0.0f;
    float sigma_sq = sigma * sigma;

    // Calculer les poids gaussiens 1D
    for (int i = 0; i < size; i++) {
        int x = i - center;
        float value = expf(-(float)(x * x) / (2.0f * sigma_sq));
        kernel[i] = value;
        sum += value;
    }

    // Normalisation
    for (int i = 0; i < size; i++) {
        kernel[i] /= sum;
    }

    return kernel;
}

/**
 * Convolution séparable 1D (horizontal ou vertical)
 */
ImageFloat* convolve_separable_1d(const ImageFloat *img, 
                                   const float *kernel_1d, 
                                   int kernel_size,
                                   int horizontal) {
    if (!img || !img->data || !kernel_1d) {
        fprintf(stderr, "Erreur: Paramètres invalides\n");
        return NULL;
    }

    ImageFloat *output = create_image_float(img->width, img->height, img->channels);
    if (!output) return NULL;

    int half_size = kernel_size / 2;
    size_t pixels_per_channel = (size_t)img->width * img->height;

    // Pour chaque canal
    for (int c = 0; c < img->channels; c++) {
        const float *src = img->data + c * pixels_per_channel;
        float *dst = output->data + c * pixels_per_channel;

        if (horizontal) {
            // Convolution horizontale
            for (int y = 0; y < img->height; y++) {
                for (int x = 0; x < img->width; x++) {
                    float sum = 0.0f;
                    
                    for (int k = 0; k < kernel_size; k++) {
                        int src_x = x + k - half_size;
                        
                        // Clamp aux bords
                        if (src_x < 0) src_x = 0;
                        if (src_x >= img->width) src_x = img->width - 1;
                        
                        sum += src[y * img->width + src_x] * kernel_1d[k];
                    }
                    
                    dst[y * img->width + x] = sum;
                }
            }
        } else {
            // Convolution verticale
            for (int y = 0; y < img->height; y++) {
                for (int x = 0; x < img->width; x++) {
                    float sum = 0.0f;
                    
                    for (int k = 0; k < kernel_size; k++) {
                        int src_y = y + k - half_size;
                        
                        // Clamp aux bords
                        if (src_y < 0) src_y = 0;
                        if (src_y >= img->height) src_y = img->height - 1;
                        
                        sum += src[src_y * img->width + x] * kernel_1d[k];
                    }
                    
                    dst[y * img->width + x] = sum;
                }
            }
        }
    }

    return output;
}

/**
 * Convolution séparable complète (deux passes 1D)
 */
ImageFloat* convolve_separable(const ImageFloat *img,
                               const float *kernel_1d,
                               int kernel_size) {
    if (!img || !kernel_1d || img->data == NULL || kernel_size <= 0) {
        fprintf(stderr, "Erreur: Paramètres invalides\n");
        return NULL;
    }

    printf("Convolution séparable: %dx%d, kernel 1D=%d\n",
           img->width, img->height, kernel_size);

    // Première passe: horizontale
    ImageFloat *temp = convolve_separable_1d(img, kernel_1d, kernel_size, 1);
    if (!temp) return NULL;

    // Deuxième passe: verticale
    ImageFloat *result = convolve_separable_1d(temp, kernel_1d, kernel_size, 0);
    
    free_image_float(temp);

    return result;
}

/**
 * Transformée de Fourier 2D directe (Real to Complex)
/**
 * Transformée de Fourier 2D directe (Real to Complex)
 */
void* fft_2d_forward(const float *img, int width, int height) {
    if (!img || width <= 0 || height <= 0) {
        fprintf(stderr, "Erreur: Paramètres FFT invalides\n");
        return NULL;
    }

    DFTI_DESCRIPTOR_HANDLE handle = NULL;
    MKL_LONG dims[2] = {(MKL_LONG)height, (MKL_LONG)width};
    MKL_LONG status;

    // 1. Créer le descripteur pour une FFT Réelle vers Complexe
    status = DftiCreateDescriptor(&handle, DFTI_SINGLE, DFTI_REAL, 2, dims);
    if (status != DFTI_NO_ERROR) return NULL;

    // 2. Configuration du placement (Out-of-place)
    DftiSetValue(handle, DFTI_PLACEMENT, DFTI_NOT_INPLACE);

    // 3. Demander le format complexe complet (Real+Imag) pour le buffer de sortie
    DftiSetValue(handle, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);

    // 4. Configuration des Strides d'ENTRÉE (Image réelle)
    // Format standard : ligne par ligne sans padding
    MKL_LONG i_strides[3] = {0, (MKL_LONG)width, 1};
    DftiSetValue(handle, DFTI_INPUT_STRIDES, i_strides);

    // 5. Configuration des Strides de SORTIE (Spectre complexe)
    // Le spectre d'une FFT réelle a une largeur de (width/2 + 1)
    MKL_LONG o_strides[3] = {0, (MKL_LONG)(width / 2 + 1), 1};
    DftiSetValue(handle, DFTI_OUTPUT_STRIDES, o_strides);

    // 6. Commit de la configuration (Essentiel avant calcul)
    status = DftiCommitDescriptor(handle);
    if (status != DFTI_NO_ERROR) {
        char* msg = DftiErrorMessage(status);
        fprintf(stderr, "Erreur MKL Commit: %s\n", msg);
        DftiFreeDescriptor(&handle);
        return NULL;
    }

    // 7. Allocation du résultat (Taille : H * (W/2 + 1) * 2 floats)
    size_t complex_count = (size_t)height * (width / 2 + 1);
    float *fft_result = (float*)mkl_malloc(complex_count * 2 * sizeof(float), 64);

    if (!fft_result) {
        fprintf(stderr, "Erreur: Allocation mémoire FFT échouée\n");
        DftiFreeDescriptor(&handle);
        return NULL;
    }

    // 8. Calcul de la FFT
    status = DftiComputeForward(handle, (void*)img, fft_result);
    
    // Nettoyage du descripteur
    DftiFreeDescriptor(&handle);

    if (status != DFTI_NO_ERROR) {
        mkl_free(fft_result);
        return NULL;
    }

    return fft_result;
}


/**
 * Transformée de Fourier 2D inverse (Complex to Real)
 */
float* fft_2d_backward(void *fft_data, int width, int height) {
    if (!fft_data || width <= 0 || height <= 0) {
        fprintf(stderr, "Erreur: Paramètres IFFT invalides\n");
        return NULL;
    }

    DFTI_DESCRIPTOR_HANDLE handle = NULL;
    MKL_LONG dims[2] = {height, width};
    
    // Créer le descripteur FFT 2D
    DftiCreateDescriptor(&handle, DFTI_SINGLE, DFTI_REAL, 2, dims);
    
    // Configuration
    DftiSetValue(handle, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    DftiSetValue(handle, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    
    // Commit
    DftiCommitDescriptor(handle);
    
    // Allocation pour le résultat réel
    size_t real_size = height * width;
    float *result = (float*)mkl_malloc(real_size * sizeof(float), 64);
    
    if (!result) {
        fprintf(stderr, "Erreur: Allocation IFFT résultat échouée\n");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // Calculer l'IFFT
    DftiComputeBackward(handle, fft_data, result);
    
    DftiFreeDescriptor(&handle);
    
    // Normalisation (MKL ne normalise pas automatiquement)
    float scale = 1.0f / (float)(width * height);
    for (size_t i = 0; i < real_size; i++) {
        result[i] *= scale;
    }
    
    return result;
}

/**
 * Multiplication point à point de deux spectres FFT (complexes)
 */
void fft_multiply(void *fft1, const void *fft2, int width, int height) {
    if (!fft1 || !fft2) return;
    
    float *f1 = (float*)fft1;
    const float *f2 = (const float*)fft2;
    
    // Taille du spectre complexe
    size_t complex_count = height * (width / 2 + 1);
    
    // Multiplication complexe: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
    for (size_t i = 0; i < complex_count; i++) {
        float a = f1[2*i];     // Partie réelle de fft1
        float b = f1[2*i + 1]; // Partie imaginaire de fft1
        float c = f2[2*i];     // Partie réelle de fft2
        float d = f2[2*i + 1]; // Partie imaginaire de fft2
        
        f1[2*i]     = a*c - b*d;  // Nouvelle partie réelle
        f1[2*i + 1] = a*d + b*c;  // Nouvelle partie imaginaire
    }
}

/**
 * Convolution via FFT (méthode rapide)
 */
ImageFloat* convolve_fft(const ImageFloat *img, const Kernel *kernel) {
    if (!img || !img->data || !kernel || !kernel->weights) {
        fprintf(stderr, "Erreur: Paramètres convolution FFT invalides\n");
        return NULL;
    }

    printf("Convolution FFT: %dx%d avec noyau %dx%d\n",
           img->width, img->height, kernel->size, kernel->size);

    // Créer l'image de sortie
    ImageFloat *output = create_image_float(img->width, img->height, img->channels);
    if (!output) return NULL;

    // Préparer le noyau zéro-paddé à la taille de l'image
    float *kernel_padded = (float*)mkl_calloc(img->width * img->height, sizeof(float), 64);
    if (!kernel_padded) {
        fprintf(stderr, "Erreur: Allocation kernel paddé échouée\n");
        free_image_float(output);
        return NULL;
    }

    // Copier le noyau au centre (décalé pour éviter les artefacts)
    int k_half = kernel->size / 2;
    for (int y = 0; y < kernel->size; y++) {
        for (int x = 0; x < kernel->size; x++) {
            int dst_y = (y - k_half + img->height) % img->height;
            int dst_x = (x - k_half + img->width) % img->width;
            kernel_padded[dst_y * img->width + dst_x] = kernel->weights[y * kernel->size + x];
        }
    }

    // FFT du noyau
    void *kernel_fft = fft_2d_forward(kernel_padded, img->width, img->height);
    mkl_free(kernel_padded);

    if (!kernel_fft) {
        fprintf(stderr, "Erreur: FFT kernel échouée\n");
        free_image_float(output);
        return NULL;
    }

    // Pour chaque canal
    size_t pixels_per_channel = (size_t)img->width * img->height;
    for (int c = 0; c < img->channels; c++) {
        const float *src = img->data + c * pixels_per_channel;
        float *dst = output->data + c * pixels_per_channel;

        // FFT de l'image
        void *img_fft = fft_2d_forward(src, img->width, img->height);
        if (!img_fft) {
            fprintf(stderr, "Erreur: FFT image échouée (canal %d)\n", c);
            continue;
        }

        // Multiplication dans le domaine fréquentiel
        fft_multiply(img_fft, kernel_fft, img->width, img->height);

        // IFFT pour revenir au domaine spatial
        float *result = fft_2d_backward(img_fft, img->width, img->height);
        mkl_free(img_fft);

        if (result) {
            memcpy(dst, result, pixels_per_channel * sizeof(float));
            mkl_free(result);
        }
    }

    mkl_free(kernel_fft);

    printf("Convolution FFT terminée\n");

    return output;
}

/**
 * Opérations BLAS vectorielles
 */
void blas_vector_op(const float *a, const float *b, float *result, 
                    size_t size, char operation) {
    if (!a || !b || !result) return;

    switch (operation) {
        case 'a': // Addition: result = a + b
            cblas_scopy((MKL_INT)size, a, 1, result, 1);
            cblas_saxpy((MKL_INT)size, 1.0f, b, 1, result, 1);
            break;
            
        case 's': // Soustraction: result = a - b
            cblas_scopy((MKL_INT)size, a, 1, result, 1);
            cblas_saxpy((MKL_INT)size, -1.0f, b, 1, result, 1);
            break;
            
        case 'm': // Multiplication element-wise
            #pragma omp parallel for
            for (size_t i = 0; i < size; i++) {
                result[i] = a[i] * b[i];
            }
            break;
            
        default:
            fprintf(stderr, "Opération BLAS inconnue: %c\n", operation);
    }
}

/**
 * Normalisation BLAS
 */
void blas_normalize(float *data, size_t size, float factor) {
    if (!data || factor == 0.0f) return;
    
    // result = data * (1/factor)
    cblas_sscal((MKL_INT)size, 1.0f / factor, data, 1);
}