#ifndef FILTERS_H
#define FILTERS_H

#include "image.h"

/**
 * Structure représentant un noyau de convolution
 */
typedef struct {
    int size;           // Taille du noyau (ex: 3, 5, 7)
    float *weights;     // Coefficients du filtre (size × size)
    float sigma;        // Paramètre pour filtres gaussiens
} Kernel;

/**
 * Crée un noyau vide
 * 
 * @param size Taille du noyau (doit être impair)
 * @return Pointeur vers Kernel ou NULL si erreur
 */
Kernel* create_kernel(int size);

/**
 * Libère la mémoire d'un noyau
 */
void free_kernel(Kernel *kernel);

/**
 * Crée un noyau gaussien
 * 
 * @param size Taille du noyau (impair, ex: 3, 5, 7)
 * @param sigma Écart-type de la gaussienne (ex: 1.0, 1.5)
 * @return Pointeur vers Kernel gaussien normalisé ou NULL si erreur
 */
Kernel* create_gaussian_kernel(int size, float sigma);

/**
 * Crée un noyau de moyenne (box filter)
 * 
 * @param size Taille du noyau
 * @return Pointeur vers Kernel ou NULL si erreur
 */
Kernel* create_box_kernel(int size);

/**
 * Crée un noyau de détection de bords (Sobel X)
 * 
 * @return Pointeur vers Kernel 3x3 Sobel X ou NULL si erreur
 */
Kernel* create_sobel_x_kernel(void);

/**
 * Crée un noyau de détection de bords (Sobel Y)
 * 
 * @return Pointeur vers Kernel 3x3 Sobel Y ou NULL si erreur
 */
Kernel* create_sobel_y_kernel(void);

/**
 * Affiche un noyau (debug)
 */
void print_kernel(const Kernel *kernel);

/**
 * Applique une convolution spatiale (méthode naïve, pour référence)
 * Très lent, utiliser uniquement pour tests ou petits noyaux
 * 
 * @param img Image source
 * @param kernel Noyau de convolution
 * @return Image filtrée ou NULL si erreur
 */
ImageFloat* convolve_spatial(const ImageFloat *img, const Kernel *kernel);

/**
 * Applique un filtre gaussien sur une image
 * Utilise la convolution optimisée (séparable si possible)
 * 
 * @param img Image source
 * @param kernel_size Taille du noyau (impair)
 * @param sigma Écart-type de la gaussienne
 * @return Image filtrée ou NULL si erreur
 */
ImageFloat* gaussian_filter(const ImageFloat *img, int kernel_size, float sigma);

/**
 * Applique un filtre de moyenne (box filter)
 * 
 * @param img Image source
 * @param kernel_size Taille du noyau
 * @return Image filtrée ou NULL si erreur
 */
ImageFloat* box_filter(const ImageFloat *img, int kernel_size);

/**
 * Normalise un noyau pour que la somme des coefficients = 1.0
 * Appliqué in-place (modifie le noyau directement)
 */
void normalize_kernel(Kernel *kernel);

#endif // FILTERS_H