#ifndef MKL_OPS_H
#define MKL_OPS_H

#include <stddef.h>
#include "image.h"
#include "filters.h"

/**
 * Initialise MKL avec le nombre de threads souhaité
 * 
 * @param num_threads Nombre de threads (0 = auto)
 */
void mkl_init(int num_threads);

/**
 * Affiche les informations sur la configuration MKL
 */
void mkl_print_info(void);

/**
 * Applique une convolution via FFT (méthode rapide)
 * Utilise la propriété: convolution(f, g) = IFFT(FFT(f) × FFT(g))
 * 
 * @param img Image source
 * @param kernel Noyau de convolution
 * @return Image convoluée ou NULL si erreur
 */
ImageFloat* convolve_fft(const ImageFloat *img, const Kernel *kernel);

/**
 * Applique une convolution 1D (pour filtres séparables)
 * Utilisé pour optimiser les filtres gaussiens
 * 
 * @param img Image source
 * @param kernel_1d Noyau 1D
 * @param kernel_size Taille du noyau
 * @param horizontal true pour horizontal, false pour vertical
 * @return Image convoluée ou NULL si erreur
 */
ImageFloat* convolve_separable_1d(const ImageFloat *img, 
                                   const float *kernel_1d, 
                                   int kernel_size,
                                   int horizontal);

/**
 * Applique une convolution séparable (Gaussian optimisé)
 * Décompose un noyau 2D en deux passes 1D
 * Complexité: O(W×H×2K) au lieu de O(W×H×K²)
 * 
 * @param img Image source
 * @param kernel_1d Noyau 1D gaussien
 * @param kernel_size Taille du noyau 1D
 * @return Image convoluée ou NULL si erreur
 */
ImageFloat* convolve_separable(const ImageFloat *img,
                               const float *kernel_1d,
                               int kernel_size);

/**
 * Crée un noyau gaussien 1D pour convolution séparable
 * 
 * @param size Taille du noyau (impair)
 * @param sigma Écart-type
 * @return Tableau de floats normalisé ou NULL si erreur
 */
float* create_gaussian_kernel_1d(int size, float sigma);

/**
 * Transformée de Fourier 2D directe (real to complex)
 * 
 * @param img Image source (canal unique)
 * @param width Largeur
 * @param height Hauteur
 * @return Pointeur vers données complexes ou NULL si erreur
 */
void* fft_2d_forward(const float *img, int width, int height);

/**
 * Transformée de Fourier 2D inverse (complex to real)
 * 
 * @param fft_data Données FFT complexes
 * @param width Largeur
 * @param height Hauteur
 * @return Pointeur vers données réelles ou NULL si erreur
 */
float* fft_2d_backward(void *fft_data, int width, int height);

/**
 * Multiplication point à point de deux spectres FFT
 * 
 * @param fft1 Premier spectre
 * @param fft2 Deuxième spectre
 * @param width Largeur
 * @param height Hauteur
 */
void fft_multiply(void *fft1, const void *fft2, int width, int height);

/**
 * Libère la mémoire d'un descripteur FFT
 */
void fft_cleanup(void *fft_handle);

/**
 * Applique une opération BLAS vectorielle (addition, multiplication)
 * 
 * @param a Premier vecteur
 * @param b Deuxième vecteur
 * @param result Vecteur résultat
 * @param size Taille des vecteurs
 * @param operation Type d'opération ('a'=add, 'm'=multiply)
 */
void blas_vector_op(const float *a, const float *b, float *result, 
                    size_t size, char operation);

/**
 * Normalise un vecteur (division par une constante)
 * Utilise BLAS pour l'optimisation
 * 
 * @param data Données à normaliser (in-place)
 * @param size Taille du vecteur
 * @param factor Facteur de normalisation
 */
void blas_normalize(float *data, size_t size, float factor);

#endif // MKL_OPS_H