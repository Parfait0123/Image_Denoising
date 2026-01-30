#include "io.h"
#include <stdio.h>
#include <stdlib.h>

// stb_image pour charger les images
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// stb_image_write pour sauvegarder les images
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

/**
 * Charge une image depuis un fichier
 * Formats supportés: PNG, JPEG, BMP, TGA, GIF
 */
unsigned char* load_image(const char *filename, int *width, int *height, int *channels) {
    if (!filename ) {
        fprintf(stderr, "Erreur: Nom de fichier invalide pour load_image\n");
        return NULL;
    }

    // Force 3 canaux (RGB) pour simplifier le traitement
    int desired_channels = 3;
    
    unsigned char *data = stbi_load(filename, width, height, channels, desired_channels);
    
    if (!data) {
        fprintf(stderr, "Erreur: Impossible de charger '%s'\n", filename);
        fprintf(stderr, "Raison: %s\n", stbi_failure_reason());
        return NULL;
    }

    // Mettre à jour channels avec la valeur réelle chargée
    *channels = desired_channels;

    printf("Image chargée: %s (%dx%d, %d canaux)\n", 
           filename, *width, *height, *channels);

    return data;
}

/**
 * Sauvegarde une image au format PNG
 */
int save_image_png(const char *filename, const unsigned char *data, 
                   int width, int height, int channels) {
    if (!filename || !data || width <= 0 || height <= 0 || channels <= 0) {
        fprintf(stderr, "Erreur: Paramètres invalides pour save_image_png\n");
        return 0;
    }

    // stride = largeur * nombre de canaux (pas entre deux lignes)
    int stride = width * channels;
    
    int result = stbi_write_png(filename, width, height, channels, data, stride);
    
    if (result) {
        printf("Image sauvegardée: %s (%dx%d)\n", filename, width, height);
    } else {
        fprintf(stderr, "Erreur: Impossible de sauvegarder '%s'\n", filename);
    }

    return result;
}

/**
 * Sauvegarde une image au format JPEG
 */
int save_image_jpeg(const char *filename, const unsigned char *data,
                    int width, int height, int channels, int quality) {
    if (!filename || !data || width <= 0 || height <= 0 || channels <= 0) {
        fprintf(stderr, "Erreur: Paramètres invalides pour save_image_jpeg\n");
        return 0;
    }

    // Limiter la qualité entre 1 et 100
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    int result = stbi_write_jpg(filename, width, height, channels, data, quality);
    
    if (result) {
        printf("Image sauvegardée: %s (%dx%d, qualité=%d)\n", 
               filename, width, height, quality);
    } else {
        fprintf(stderr, "Erreur: Impossible de sauvegarder '%s'\n", filename);
    }

    return result;
}
