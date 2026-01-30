#include "image.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mkl.h>

/**
 * Crée une ImageFloat avec allocation mémoire alignée MKL (64 bytes)
 */
ImageFloat* create_image_float(int width, int height, int channels) {
    if (width <= 0 || height <= 0 || channels <= 0) {
        fprintf(stderr, "Erreur: Dimensions invalides (%dx%dx%d)\n", 
                width, height, channels);
        return NULL;
    }

    ImageFloat *img = (ImageFloat*)malloc(sizeof(ImageFloat));
    if (!img) {
        fprintf(stderr, "Erreur: Allocation mémoire ImageFloat échouée\n");
        return NULL;
    }

    img->width = width;
    img->height = height;
    img->channels = channels;

    // Allocation alignée pour optimisation MKL (AVX-512)
    size_t total_size = (size_t)width * height * channels;
    img->data = (float*)mkl_malloc(total_size * sizeof(float), 64);

    if (!img->data) {
        fprintf(stderr, "Erreur: Allocation mémoire MKL échouée\n");
        free(img);
        return NULL;
    }

    // Initialiser à zéro
    memset(img->data, 0, total_size * sizeof(float));

    return img;
}

/**
 * Libère la mémoire d'une ImageFloat
 */
void free_image_float(ImageFloat *img) {
    if (img) {
        if (img->data) {
            mkl_free(img->data);
        }
        free(img);
    }
}

/**
 * Convertit format interleaved (RGBRGBRGB...) vers planar (RRR...GGG...BBB...)
 */
ImageFloat* interleaved_to_planar(const unsigned char *data, 
                                   int width, int height, int channels) {
    if (!data) {
        fprintf(stderr, "Erreur: Données source NULL\n");
        return NULL;
    }

    ImageFloat *img = create_image_float(width, height, channels);
    if (!img) return NULL;

    size_t pixels_per_channel = (size_t)width * height;

    // Conversion et réorganisation
    for (int c = 0; c < channels; c++) {
        float *channel_ptr = img->data + c * pixels_per_channel;
        
        for (size_t i = 0; i < pixels_per_channel; i++) {
            // Lire le pixel à la position i, canal c
            channel_ptr[i] = (float)data[i * channels + c];
        }
    }

    printf("Conversion interleaved → planar: %dx%d (%d canaux)\n", 
           width, height, channels);

    return img;
}

/**
 * Convertit format planar (RRR...GGG...BBB...) vers interleaved (RGBRGBRGB...)
 */
unsigned char* planar_to_interleaved(const ImageFloat *img) {
    if (!img || !img->data) {
        fprintf(stderr, "Erreur: Image source invalide\n");
        return NULL;
    }

    size_t total_size = (size_t)img->width * img->height * img->channels;
    unsigned char *data = (unsigned char*)malloc(total_size * sizeof(unsigned char));

    if (!data) {
        fprintf(stderr, "Erreur: Allocation mémoire interleaved échouée\n");
        return NULL;
    }

    size_t pixels_per_channel = (size_t)img->width * img->height;

    // Conversion et réorganisation
    for (int c = 0; c < img->channels; c++) {
        const float *channel_ptr = img->data + c * pixels_per_channel;
        
        for (size_t i = 0; i < pixels_per_channel; i++) {
            // Clamping [0, 255]
            float val = channel_ptr[i];
            if (val < 0.0f) val = 0.0f;
            if (val > 255.0f) val = 255.0f;
            
            data[i * img->channels + c] = (unsigned char)(val + 0.5f); // Arrondi
        }
    }

    printf("Conversion planar → interleaved: %dx%d (%d canaux)\n", 
           img->width, img->height, img->channels);

    return data;
}

/**
 * Calcule le padding nécessaire pour un noyau
 */
PaddingConfig calculate_padding(int kernel_size) {
    PaddingConfig padding;
    int pad = (kernel_size - 1) / 2;
    
    padding.top = pad;
    padding.bottom = pad;
    padding.left = pad;
    padding.right = pad;
    
    return padding;
}

/**
 * Ajoute du padding autour de l'image (edge replication)
 */
ImageFloat* add_padding(const ImageFloat *img, PaddingConfig padding) {
    if (!img || !img->data) {
        fprintf(stderr, "Erreur: Image source invalide\n");
        return NULL;
    }

    int new_width = img->width + padding.left + padding.right;
    int new_height = img->height + padding.top + padding.bottom;

    ImageFloat *padded = create_image_float(new_width, new_height, img->channels);
    if (!padded) return NULL;

    size_t orig_pixels = (size_t)img->width * img->height;
    size_t padded_pixels = (size_t)new_width * new_height;

    // Pour chaque canal
    for (int c = 0; c < img->channels; c++) {
        const float *src_channel = img->data + c * orig_pixels;
        float *dst_channel = padded->data + c * padded_pixels;

        // Copier le contenu central
        for (int y = 0; y < img->height; y++) {
            for (int x = 0; x < img->width; x++) {
                int src_idx = y * img->width + x;
                int dst_idx = (y + padding.top) * new_width + (x + padding.left);
                dst_channel[dst_idx] = src_channel[src_idx];
            }
        }

        // Réplication des bords (edge replication)
        
        // Bord haut
        for (int y = 0; y < padding.top; y++) {
            for (int x = 0; x < new_width; x++) {
                int src_x = x - padding.left;
                if (src_x < 0) src_x = 0;
                if (src_x >= img->width) src_x = img->width - 1;
                
                int src_idx = 0 * img->width + src_x;
                int dst_idx = y * new_width + x;
                dst_channel[dst_idx] = src_channel[src_idx];
            }
        }

        // Bord bas
        for (int y = img->height + padding.top; y < new_height; y++) {
            for (int x = 0; x < new_width; x++) {
                int src_x = x - padding.left;
                if (src_x < 0) src_x = 0;
                if (src_x >= img->width) src_x = img->width - 1;
                
                int src_idx = (img->height - 1) * img->width + src_x;
                int dst_idx = y * new_width + x;
                dst_channel[dst_idx] = src_channel[src_idx];
            }
        }

        // Bord gauche
        for (int y = padding.top; y < img->height + padding.top; y++) {
            for (int x = 0; x < padding.left; x++) {
                int src_y = y - padding.top;
                int src_idx = src_y * img->width + 0;
                int dst_idx = y * new_width + x;
                dst_channel[dst_idx] = src_channel[src_idx];
            }
        }

        // Bord droit
        for (int y = padding.top; y < img->height + padding.top; y++) {
            for (int x = img->width + padding.left; x < new_width; x++) {
                int src_y = y - padding.top;
                int src_idx = src_y * img->width + (img->width - 1);
                int dst_idx = y * new_width + x;
                dst_channel[dst_idx] = src_channel[src_idx];
            }
        }
    }

    printf("Padding ajouté: %dx%d → %dx%d\n", 
           img->width, img->height, new_width, new_height);

    return padded;
}

/**
 * Clip les valeurs dans l'intervalle [min, max]
 */
void clip_values(ImageFloat *img, float min_val, float max_val) {
    if (!img || !img->data) {
        fprintf(stderr, "Erreur: Image invalide pour clipping\n");
        return;
    }

    size_t total_size = (size_t)img->width * img->height * img->channels;

    for (size_t i = 0; i < total_size; i++) {
        if (img->data[i] < min_val) {
            img->data[i] = min_val;
        } else if (img->data[i] > max_val) {
            img->data[i] = max_val;
        }
    }
}

/**
 * Copie une ImageFloat (deep copy)
 */
ImageFloat* copy_image_float(const ImageFloat *src) {
    if (!src || !src->data) {
        fprintf(stderr, "Erreur: Image source invalide\n");
        return NULL;
    }

    ImageFloat *dst = create_image_float(src->width, src->height, src->channels);
    if (!dst) return NULL;

    size_t total_size = (size_t)src->width * src->height * src->channels;
    memcpy(dst->data, src->data, total_size * sizeof(float));

    return dst;
}