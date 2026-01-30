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
        fprintf(stderr, "Erreur: Taille de noyau invalide (doit être impair)\n");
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
    if (!img || !kernel_1d) {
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
 * Fonction de debug pour vérifier les paramètres FFT
 */
static void print_fft_error(MKL_LONG status, const char* function_name) {
    switch(status) {
        case DFTI_UNIMPLEMENTED:
            fprintf(stderr, "%s: DFTI_UNIMPLEMENTED\n", function_name);
            break;
        case DFTI_MEMORY_ERROR:
            fprintf(stderr, "%s: DFTI_MEMORY_ERROR\n", function_name);
            break;
        case DFTI_INVALID_CONFIGURATION:
            fprintf(stderr, "%s: DFTI_INVALID_CONFIGURATION\n", function_name);
            break;
        case DFTI_INCONSISTENT_CONFIGURATION:
            fprintf(stderr, "%s: DFTI_INCONSISTENT_CONFIGURATION\n", function_name);
            break;
        case DFTI_MULTITHREADED_ERROR:
            fprintf(stderr, "%s: DFTI_MULTITHREADED_ERROR\n", function_name);
            break;
        case DFTI_BAD_DESCRIPTOR:
            fprintf(stderr, "%s: DFTI_BAD_DESCRIPTOR\n", function_name);
            break;
        default:
            fprintf(stderr, "%s: Erreur inconnue (status=%ld)\n", function_name, status);
    }
}

/**
 * Transformée de Fourier 2D directe - Version simplifiée et robuste
 */
void* fft_2d_forward(const float *img, int width, int height) {
    if (!img || width <= 0 || height <= 0) {
        fprintf(stderr, "Erreur: Paramètres FFT invalides\n");
        return NULL;
    }

    DFTI_DESCRIPTOR_HANDLE handle = NULL;
    MKL_LONG dims[2] = {height, width};
    MKL_LONG status;
    
    printf("FFT 2D: %dx%d\n", width, height);
    
    // 1. Créer le descripteur pour DFTI_REAL
    status = DftiCreateDescriptor(&handle, DFTI_SINGLE, DFTI_REAL, 2, dims);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiCreateDescriptor");
        return NULL;
    }
    
    // 2. Définir le format de stockage conjugué-pair (obligatoire pour DFTI_REAL)
    status = DftiSetValue(handle, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_CONJUGATE_EVEN_STORAGE");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 3. Pas de scaling lors de la transformée directe
    status = DftiSetValue(handle, DFTI_FORWARD_SCALE, 1.0f);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_FORWARD_SCALE");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 4. Scaling pour l'inverse (sera appliqué plus tard)
    status = DftiSetValue(handle, DFTI_BACKWARD_SCALE, 1.0f / (width * height));
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_BACKWARD_SCALE");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 5. Placement: NOT_INPLACE (plus stable)
    status = DftiSetValue(handle, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_PLACEMENT");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 6. Finaliser la configuration
    status = DftiCommitDescriptor(handle);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiCommitDescriptor");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 7. Calculer la taille du buffer de sortie
    // Pour DFTI_REAL avec DFTI_NOT_INPLACE, la taille est: height * (width/2 + 1) * 2
    size_t out_size = (size_t)height * (width/2 + 1) * 2;
    float* fft_result = (float*)mkl_malloc(out_size * sizeof(float), 64);
    if (!fft_result) {
        fprintf(stderr, "Erreur: Allocation mémoire pour FFT échouée\n");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 8. Exécuter la FFT
    status = DftiComputeForward(handle, (float*)img, fft_result);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiComputeForward");
        mkl_free(fft_result);
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 9. Libérer le descripteur
    DftiFreeDescriptor(&handle);
    
    return fft_result;
}

/**
 * Transformée de Fourier 2D inverse - Version simplifiée et robuste
 */
float* fft_2d_backward(void *fft_data, int width, int height) {
    if (!fft_data || width <= 0 || height <= 0) {
        fprintf(stderr, "Erreur: Paramètres IFFT invalides\n");
        return NULL;
    }

    DFTI_DESCRIPTOR_HANDLE handle = NULL;
    MKL_LONG dims[2] = {height, width};
    MKL_LONG status;
    
    printf("IFFT 2D: %dx%d\n", width, height);
    
    // 1. Créer le descripteur pour DFTI_REAL
    status = DftiCreateDescriptor(&handle, DFTI_SINGLE, DFTI_REAL, 2, dims);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiCreateDescriptor (IFFT)");
        return NULL;
    }
    
    // 2. Définir le format de stockage conjugué-pair
    status = DftiSetValue(handle, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_CONJUGATE_EVEN_STORAGE (IFFT)");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 3. Scaling inverse (doit correspondre à la FFT)
    status = DftiSetValue(handle, DFTI_BACKWARD_SCALE, 1.0f / (width * height));
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_BACKWARD_SCALE (IFFT)");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 4. Placement: NOT_INPLACE
    status = DftiSetValue(handle, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiSetValue DFTI_PLACEMENT (IFFT)");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 5. Finaliser la configuration
    status = DftiCommitDescriptor(handle);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiCommitDescriptor (IFFT)");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 6. Allouer le buffer de sortie (domaine spatial réel)
    size_t real_size = (size_t)height * width;
    float* spatial_result = (float*)mkl_malloc(real_size * sizeof(float), 64);
    if (!spatial_result) {
        fprintf(stderr, "Erreur: Allocation mémoire pour IFFT échouée\n");
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 7. Exécuter l'IFFT
    status = DftiComputeBackward(handle, fft_data, spatial_result);
    if (status != DFTI_NO_ERROR) {
        print_fft_error(status, "DftiComputeBackward");
        mkl_free(spatial_result);
        DftiFreeDescriptor(&handle);
        return NULL;
    }
    
    // 8. Libérer le descripteur
    DftiFreeDescriptor(&handle);
    
    return spatial_result;
}

/**
 * Multiplication de deux spectres FFT
 */
void fft_multiply(void *fft1, const void *fft2, int width, int height) {
    if (!fft1 || !fft2) return;
    
    float* f1 = (float*)fft1;
    const float* f2 = (const float*)fft2;
    
    // La représentation est: chaque ligne a (width/2 + 1) nombres complexes
    // Donc 2*(width/2 + 1) floats par ligne
    int row_stride = 2 * (width/2 + 1);
    
    for (int y = 0; y < height; y++) {
        int row_start = y * row_stride;
        
        // Traitement spécial pour le premier et dernier élément (si width pair)
        for (int x = 0; x <= width/2; x++) {
            if (x == 0 || (width % 2 == 0 && x == width/2)) {
                // Éléments purement réels (DC et Nyquist si width pair)
                int idx = row_start + x;
                f1[idx] *= f2[idx];
            } else {
                // Nombres complexes
                int re_idx = row_start + 2*x - 1;
                int im_idx = row_start + 2*x;
                
                float a_re = f1[re_idx];
                float a_im = f1[im_idx];
                float b_re = f2[re_idx];
                float b_im = f2[im_idx];
                
                // Multiplication complexe: (a_re + i*a_im) * (b_re + i*b_im)
                f1[re_idx] = a_re * b_re - a_im * b_im;
                f1[im_idx] = a_re * b_im + a_im * b_re;
            }
        }
    }
}

/**
 * Convolution via FFT
 */
ImageFloat* convolve_fft(const ImageFloat *img, const Kernel *kernel) {
    if (!img || !img->data || !kernel || !kernel->weights) {
        fprintf(stderr, "Erreur: Paramètres convolution FFT invalides\n");
        return NULL;
    }

    printf("Convolution FFT: image %dx%d, noyau %dx%d\n",
           img->width, img->height, kernel->size, kernel->size);

    // Créer l'image de sortie
    ImageFloat *output = create_image_float(img->width, img->height, img->channels);
    if (!output) return NULL;

    // 1. Préparer le noyau paddé
    size_t img_pixels = (size_t)img->width * img->height;
    float *kernel_padded = (float*)mkl_calloc(img_pixels, sizeof(float), 64);
    if (!kernel_padded) {
        fprintf(stderr, "Erreur: Allocation kernel paddé échouée\n");
        free_image_float(output);
        return NULL;
    }
    
    // Placer le noyau en haut à gauche (convolution circulaire)
    for (int ky = 0; ky < kernel->size; ky++) {
        for (int kx = 0; kx < kernel->size; kx++) {
            int y = ky;
            int x = kx;
            if (y < img->height && x < img->width) {
                kernel_padded[y * img->width + x] = kernel->weights[ky * kernel->size + kx];
            }
        }
    }
    
    // 2. FFT du noyau
    void *kernel_fft = fft_2d_forward(kernel_padded, img->width, img->height);
    mkl_free(kernel_padded);
    
    if (!kernel_fft) {
        fprintf(stderr, "Erreur: FFT du noyau échouée\n");
        free_image_float(output);
        return NULL;
    }
    
    // 3. Traiter chaque canal
    size_t pixels_per_channel = (size_t)img->width * img->height;
    for (int c = 0; c < img->channels; c++) {
        printf("  Traitement du canal %d/%d\n", c+1, img->channels);
        
        const float *src = img->data + c * pixels_per_channel;
        float *dst = output->data + c * pixels_per_channel;
        
        // 4. FFT de l'image (canal courant)
        void *img_fft = fft_2d_forward(src, img->width, img->height);
        if (!img_fft) {
            fprintf(stderr, "Erreur: FFT du canal %d échouée\n", c);
            continue;
        }
        
        // 5. Multiplication dans le domaine fréquentiel
        fft_multiply(img_fft, kernel_fft, img->width, img->height);
        
        // 6. IFFT pour revenir au domaine spatial
        float *result = fft_2d_backward(img_fft, img->width, img->height);
        mkl_free(img_fft);
        
        if (result) {
            // Copier le résultat
            memcpy(dst, result, pixels_per_channel * sizeof(float));
            mkl_free(result);
        } else {
            fprintf(stderr, "Erreur: IFFT du canal %d échouée\n", c);
            // Remplir par des zéros en cas d'erreur
            memset(dst, 0, pixels_per_channel * sizeof(float));
        }
    }
    
    // 7. Nettoyer
    mkl_free(kernel_fft);
    
    printf("Convolution FFT terminée avec succès\n");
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