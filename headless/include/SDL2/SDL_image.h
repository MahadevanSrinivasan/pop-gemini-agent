#ifndef HEADLESS_SDL_IMAGE_H
#define HEADLESS_SDL_IMAGE_H

#include <SDL2/SDL.h>

SDL_Surface* IMG_Load(const char* file);
SDL_Surface* IMG_Load_RW(SDL_RWops* src, int freesrc);
const char* IMG_GetError(void);
int IMG_SavePNG(SDL_Surface* surface, const char* file);

#endif
