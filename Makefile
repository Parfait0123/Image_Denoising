CC = gcc
CFLAGS = -Wall -Wextra -O2 -I./include -std=c99
LDFLAGS =  -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl
SRCDIR = src
BINDIR = bin
TARGET = $(BINDIR)/main

SOURCES = $(wildcard $(SRCDIR)/*.c)
OBJECTS = $(SOURCES:.c=.o)

all: $(BINDIR) $(TARGET)

$(BINDIR):
	mkdir -p $(BINDIR)

# Utilisation de $(OBJECTS) au lieu de $^ pour éviter d'inclure le dossier bin dans la commande gcc
$(TARGET): $(OBJECTS) | $(BINDIR)
	$(CC) $(CFLAGS) -o $@ $(OBJECTS) $(LDFLAGS)

$(SRCDIR)/%.o: $(SRCDIR)/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -rf $(BINDIR) $(SRCDIR)/*.o

distclean: clean
	rm -f $(TARGET)

run: $(TARGET)
	./$(TARGET) "data/input/parfait.jpeg" "data/output/parfait_denoised.png"


.PHONY: all clean distclean run
