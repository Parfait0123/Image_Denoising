#include "io.h"
#include "image.h"
#include <stdio.h>
#include <stdlib.h>

/**
 * Test simple des conversions interleaved ↔ planar
 */
int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: %s <input.png> <output.png>\n", argv[0]);
        return 1;
    }

    const char *input_file = argv[1];
    const char *output_file = argv[2];

    printf("=== Test de conversion image ===\n\n");

    // 1. Charger l'image (format interleaved, unsigned char)
    int width, height, channels;
    unsigned char *img_data = load_image(input_file, &width, &height, &channels);
    if (!img_data) {
        fprintf(stderr, "Échec du chargement\n");
        return 1;
    }

    // 2. Convertir vers planar (float)
    ImageFloat *img_float = interleaved_to_planar(img_data, width, height, channels);
    if (!img_float) {
        fprintf(stderr, "Échec de la conversion vers planar\n");
        stbi_image_free(img_data);
        return 1;
    }

    // 3. Tester le padding
    PaddingConfig padding = calculate_padding(35); // Pour un noyau 5x5
    printf("\nPadding calculé: top=%d, bottom=%d, left=%d, right=%d\n",
           padding.top, padding.bottom, padding.left, padding.right);

    ImageFloat *img_padded = add_padding(img_float, padding);
    if (!img_padded) {
        fprintf(stderr, "Échec du padding\n");
        free_image_float(img_float);
        stbi_image_free(img_data);
        return 1;
    }

    // 4. Tester le clipping (simuler un traitement qui pourrait déborder)
    printf("\nTest de clipping...\n");
    //clip_values(img_float, 0.0f, 255.0f);

    // 5. Reconvertir vers interleaved (unsigned char)
    unsigned char *img_output = planar_to_interleaved(img_padded);
    if (!img_output) {
        fprintf(stderr, "Échec de la conversion vers interleaved\n");
        free_image_float(img_padded);
        free_image_float(img_float);
        stbi_image_free(img_data);
        return 1;
    }

    // 6. Sauvegarder l'image
    if (!save_image_png(output_file, img_output, img_padded->width, img_padded->height, channels)) {
        fprintf(stderr, "Échec de la sauvegarde\n");
        free(img_output);
        free_image_float(img_padded);
        free_image_float(img_float);
        stbi_image_free(img_data);
        return 1;
    }

    // 7. Afficher les infos
    printf("\n=== Résumé ===\n");
    printf("Image originale: %dx%d (%d canaux)\n", width, height, channels);
    printf("Image paddée: %dx%d\n", img_padded->width, img_padded->height);
    printf("Taille mémoire planar: %ld bytes\n", 
           (long)(width * height * channels * sizeof(float)));

    // Nettoyage
    free(img_output);
    free_image_float(img_padded);
    free_image_float(img_float);
    stbi_image_free(img_data);

    printf("\n✅ Test terminé avec succès!\n");

    return 0;
}