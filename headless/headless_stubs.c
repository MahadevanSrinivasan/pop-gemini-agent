#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <SDL2/SDL.h>
#include <SDL2/SDL_image.h>

extern uint16_t is_restart_level;
extern uint16_t current_level;
extern uint16_t next_level;
extern uint16_t hitp_curr;
extern int16_t is_feather_fall;
extern void __real_update_screen(void);

typedef SDL_Surface* (*PopPngDecodeFn)(const uint8_t* data, int size);

int g_render_enabled = 0;
static PopPngDecodeFn g_png_decoder = NULL;

int pop_has_native_sdl_image(void) {
#ifdef HAVE_SDL2_IMAGE
	return 1;
#else
	return 0;
#endif
}

void pop_set_png_decoder(PopPngDecodeFn fn) {
	g_png_decoder = fn;
}

SDL_Surface* pop_create_surface_indexed8(
	int w,
	int h,
	const uint8_t* pixels,
	int src_pitch,
	const uint8_t* palette_rgba,
	int ncolors
) {
	if (w <= 0 || h <= 0 || pixels == NULL || src_pitch < w) {
		return NULL;
	}
	SDL_Surface* s = SDL_CreateRGBSurface(0, w, h, 8, 0, 0, 0, 0);
	if (s == NULL || s->pixels == NULL || s->pitch < w) {
		if (s != NULL) {
			SDL_FreeSurface(s);
		}
		return NULL;
	}
	if (palette_rgba != NULL && ncolors > 0 && s->format != NULL && s->format->palette != NULL) {
		SDL_Color cols[256];
		int cnt = ncolors > 256 ? 256 : ncolors;
		for (int i = 0; i < cnt; ++i) {
			cols[i].r = palette_rgba[i * 4 + 0];
			cols[i].g = palette_rgba[i * 4 + 1];
			cols[i].b = palette_rgba[i * 4 + 2];
			cols[i].a = palette_rgba[i * 4 + 3];
		}
		SDL_SetPaletteColors(s->format->palette, cols, 0, cnt);
	}
	for (int y = 0; y < h; ++y) {
		memcpy((uint8_t*)s->pixels + y * s->pitch, pixels + (size_t)y * (size_t)src_pitch, (size_t)w);
	}
	return s;
}

SDL_Surface* pop_create_surface_rgba32(
	int w,
	int h,
	const uint8_t* rgba_pixels,
	int src_pitch
) {
	if (w <= 0 || h <= 0 || rgba_pixels == NULL || src_pitch < w * 4) {
		return NULL;
	}
	SDL_Surface* s = SDL_CreateRGBSurfaceWithFormat(
		0, w, h, 32, SDL_PIXELFORMAT_RGBA32
	);
	if (s == NULL || s->pixels == NULL || s->pitch < w * 4) {
		if (s != NULL) {
			SDL_FreeSurface(s);
		}
		return NULL;
	}
	for (int y = 0; y < h; ++y) {
		memcpy(
			(uint8_t*)s->pixels + y * s->pitch,
			rgba_pixels + (size_t)y * (size_t)src_pitch,
			(size_t)w * 4
		);
	}
	return s;
}

#ifndef HAVE_SDL2_IMAGE
static SDL_Surface* decode_rw_with_callback(SDL_RWops* src) {
	if (src == NULL || g_png_decoder == NULL) {
		return NULL;
	}
	Sint64 cur = SDL_RWtell(src);
	Sint64 total = SDL_RWsize(src);
	if (total <= 0 || total > 16 * 1024 * 1024) {
		return NULL;
	}
	if (cur > 0) {
		SDL_RWseek(src, 0, RW_SEEK_SET);
	}
	uint8_t* buf = (uint8_t*)malloc((size_t)total);
	if (buf == NULL) {
		return NULL;
	}
	size_t read_total = 0;
	while (read_total < (size_t)total) {
		size_t n = SDL_RWread(src, buf + read_total, 1, (size_t)total - read_total);
		if (n == 0) {
			break;
		}
		read_total += n;
	}
	SDL_Surface* surf = NULL;
	if (read_total > 0) {
		surf = g_png_decoder(buf, (int)read_total);
	}
	free(buf);
	return surf;
}

SDL_Surface* IMG_Load_RW(SDL_RWops* src, int freesrc) {
	SDL_Surface* surf = NULL;
	if (g_png_decoder != NULL && src != NULL) {
		surf = decode_rw_with_callback(src);
	}
	if (freesrc && src != NULL) {
		SDL_RWclose(src);
	}
	if (surf != NULL) {
		return surf;
	}
	return SDL_CreateRGBSurface(0, 1, 1, 8, 0, 0, 0, 0);
}

SDL_Surface* IMG_Load(const char* file) {
	if (g_png_decoder != NULL && file != NULL) {
		SDL_RWops* rw = SDL_RWFromFile(file, "rb");
		if (rw != NULL) {
			return IMG_Load_RW(rw, 1);
		}
	}
	return SDL_CreateRGBSurface(0, 1, 1, 8, 0, 0, 0, 0);
}

const char* IMG_GetError(void) {
	return "";
}

int IMG_SavePNG(SDL_Surface* surface, const char* file) {
	(void)surface;
	(void)file;
	return 0;
}
#endif

void __wrap_SDL_Delay(Uint32 ms) {
	(void)ms;
}

void __wrap_update_screen(void) {
	if (g_render_enabled) {
		__real_update_screen();
	}
}

void __wrap_play_sound_from_buffer(void* buffer) {
	(void)buffer;
}

int __wrap_check_sound_playing(void) {
	if (is_feather_fall > 0 && is_feather_fall <= 225 && hitp_curr > 0 && next_level == current_level) {
		return 1;
	}
	return 0;
}

void __wrap_start_game(void) {
	is_restart_level = 1;
}

void __wrap_show_dialog(const char* text) {
	(void)text;
}

int __wrap_showmessage(char* text, int arg_4, void* arg_0) {
	(void)text;
	(void)arg_4;
	(void)arg_0;
	return 0;
}
