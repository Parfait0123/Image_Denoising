#ifndef IMAGE_H
#define IMAGE_H

#include <stdint.h>

/**
 * Structure pour une image en format planar (float)
 * Format: RRR...GGG...BBB... (canaux séparés)
 */
typedef struct {
    int width;
    int height;
    int channels;     // 3 pour RGB
    float *data;      // Format PLANAR, aligné pour MKL
} ImageFloat;

/**
 * Structure pour définir le padding
 */
typedef struct {
    int top;
    int bottom;
    int left;
    int right;
} PaddingConfig;

/**
 * Crée une ImageFloat vide avec allocation mémoire alignée MKL
 * 
 * @param width Largeur de l'image
 * @param height Hauteur de l'image
 * @param channels Nombre de canaux (généralement 3)
 * @return Pointeur vers ImageFloat ou NULL si erreur
 */
ImageFloat* create_image_float(int width, int height, int channels);

/**
 * Libère la mémoire d'une ImageFloat (utilise mkl_free)
 */
void free_image_float(ImageFloat *img);

/**
 * Convertit unsigned char (0-255) vers float (0.0-255.0)
 * Format interleaved (RGBRGBRGB...) → planar (RRR...GGG...BBB...)
 * 
 * @param data Données source (format interleaved)
 * @param width Largeur
 * @param height Hauteur
 * @param channels Nombre de canaux
 * @return ImageFloat en format planar ou NULL si erreur
 */
ImageFloat* interleaved_to_planar(const unsigned char *data, 
                                   int width, int height, int channels);

/**
 * Convertit float (0.0-255.0) vers unsigned char (0-255)
 * Format planar (RRR...GGG...BBB...) → interleaved (RGBRGBRGB...)
 * 
 * @param img Image source en format planar
 * @return Données en format interleaved ou NULL si erreur
 */
unsigned char* planar_to_interleaved(const ImageFloat *img);

/**
 * Ajoute du padding (bordure) autour de l'image
 * Utilise la réplication des bords (edge replication)
 * 
 * @param img Image source
 * @param padding Configuration du padding
 * @return Nouvelle ImageFloat avec padding ou NULL si erreur
 */
ImageFloat* add_padding(const ImageFloat *img, PaddingConfig padding);

/**
 * Calcule le padding nécessaire pour un noyau de taille donnée
 * 
 * @param kernel_size Taille du noyau (ex: 3, 5, 7)
 * @return Configuration de padding symétrique
 */
PaddingConfig calculate_padding(int kernel_size);

/**
 * Clip les valeurs d'une image dans l'intervalle [min, max]
 * Appliqué in-place (modifie l'image directement)
 * 
 * @param img Image à clipper
 * @param min_val Valeur minimale (généralement 0.0)
 * @param max_val Valeur maximale (généralement 255.0)
 */
void clip_values(ImageFloat *img, float min_val, float max_val);

/**
 * Copie une ImageFloat (deep copy)
 * 
 * @param src Image source
 * @return Nouvelle ImageFloat copiée ou NULL si erreur
 */
ImageFloat* copy_image_float(const ImageFloat *src);

#endif // IMAGE_H