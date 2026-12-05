CC = gcc
SDLPOP_DIR = SDLPoP/src
BUILD_DIR = build
TARGET = libsdlpop_headless.so

SDLPOP_SRCS = \
	data.c seg000.c seg001.c seg002.c seg003.c seg004.c \
	seg005.c seg006.c seg007.c seg008.c seg009.c seqtbl.c \
	replay.c options.c lighting.c screenshot.c menu.c \
	midi.c opl3.c stb_vorbis.c

SDLPOP_OBJS = $(addprefix $(BUILD_DIR)/,$(SDLPOP_SRCS:.c=.o))
HEADLESS_OBJS = $(BUILD_DIR)/headless_api.o $(BUILD_DIR)/headless_stubs.o

SDL_CFLAGS := $(shell sdl2-config --cflags)
SDL_LIBS := $(shell sdl2-config --libs)
HAS_SDL2_IMAGE := $(shell pkg-config --exists SDL2_image 2>/dev/null && echo 1 || echo 0)

ifeq ($(HAS_SDL2_IMAGE),1)
SDL_IMAGE_CPPFLAGS := -DHAVE_SDL2_IMAGE=1 $(shell pkg-config --cflags SDL2_image)
SDL_IMAGE_LIBS := $(shell pkg-config --libs SDL2_image)
else
SDL_IMAGE_CPPFLAGS := -Iinclude
SDL_IMAGE_LIBS :=
endif

CPPFLAGS = -D_GNU_SOURCE=1 $(SDL_IMAGE_CPPFLAGS) -I$(SDLPOP_DIR)
CFLAGS = -std=c99 -O2 -fPIC -Wall $(SDL_CFLAGS)
LDFLAGS = -shared -Wl,--wrap=SDL_Delay -Wl,--wrap=update_screen -Wl,--wrap=play_sound_from_buffer -Wl,--wrap=check_sound_playing -Wl,--wrap=start_game -Wl,--wrap=show_dialog -Wl,--wrap=showmessage
LIBS = $(SDL_LIBS) $(SDL_IMAGE_LIBS) -lm

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: $(SDLPOP_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/headless_api.o: headless_api.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/headless_stubs.o: headless_stubs.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(TARGET): $(SDLPOP_OBJS) $(HEADLESS_OBJS)
	$(CC) $(LDFLAGS) $(SDLPOP_OBJS) $(HEADLESS_OBJS) -o $@ $(LIBS)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all clean
