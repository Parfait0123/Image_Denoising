#ifndef IO_H
#define IO_H

#include <stdint.h>

/**
 * Charge une image depuis un fichier (PNG, JPEG, BMP)
 * 
 * @param filename Chemin vers le fichier image
 * @param width Pointeur pour stocker la largeur
 * @param height Pointeur pour stocker la hauteur
 * @param channels Pointeur pour stocker le nombre de canaux (3 pour RGB)
 * @return Pointeur vers les données RGB entrelacées (RGBRGBRGB...) ou NULL si erreur
 */
unsigned char* load_image(const char *filename, int *width, int *height, int *channels);

/**
 * Sauvegarde une image au format PNG
 * 
 * @param filename Chemin du fichier de sortie
 * @param data Données RGB entrelacées (RGBRGBRGB...)
 * @param width Largeur de l'image
 * @param height Hauteur de l'image
 * @param channels Nombre de canaux (3 pour RGB)
 * @return 1 si succès, 0 si erreur
 */
int save_image_png(const char *filename, const unsigned char *data, 
                   int width, int height, int channels);

/**
 * Sauvegarde une image au format JPEG
 * 
 * @param filename Chemin du fichier de sortie
 * @param data Données RGB entrelacées (RGBRGBRGB...)
 * @param width Largeur de l'image
 * @param height Hauteur de l'image
 * @param channels Nombre de canaux (3 pour RGB)
 * @param quality Qualité JPEG (1-100, recommandé: 90-95)
 * @return 1 si succès, 0 si erreur
 */
int save_image_jpeg(const char *filename, const unsigned char *data,
                    int width, int height, int channels, int quality);

#endif // IO_H