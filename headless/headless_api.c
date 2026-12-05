#include "common.h"
#include <string.h>
#include <stdlib.h>

extern dat_type* dathandle;
extern byte* level_var_palettes;
extern word need_redraw_because_flipped;
extern char exe_dir[POP_MAX_PATH];
extern bool found_exe_dir;
extern int digi_unavailable;
extern int g_render_enabled;
extern void load_font(void);

static bool g_headless_initialized = false;
static bool g_sprites_rendered = false;
static char g_arg0[POP_MAX_PATH + 16];
static char g_arg1[] = "mute";
static char* g_headless_argv[3] = { g_arg0, g_arg1, NULL };

#pragma pack(push, 1)
typedef struct PopCharState {
	uint8_t frame;
	uint8_t x;
	uint8_t y;
	int8_t direction;
	int8_t curr_col;
	int8_t curr_row;
	uint8_t action;
	int8_t fall_x;
	int8_t fall_y;
	uint8_t room;
	uint8_t repeat;
	uint8_t charid;
	uint8_t sword;
	int8_t alive;
	uint16_t curr_seq;
} PopCharState;

typedef struct PopState {
	int16_t level;
	int16_t drawn_room;
	int16_t have_sword;
	int16_t hitp_curr;
	int16_t hitp_max;
	int16_t guardhp_curr;
	int16_t next_level;
	int16_t level_completed;
	PopCharState kid;
	PopCharState guard;
	uint8_t room_links[4];       // left, right, up, down for drawn_room
	uint8_t curr_fg[30];
	uint8_t curr_bg[30];
	uint8_t above_bottom_fg[10];
	uint8_t above_bottom_bg[10];
	uint8_t below_top_fg[10];
	uint8_t below_top_bg[10];
	uint8_t left_edge_fg[3];
	uint8_t left_edge_bg[3];
	uint8_t right_edge_fg[3];
	uint8_t right_edge_bg[3];
	int16_t is_feather_fall;
} PopState;
#pragma pack(pop)

typedef struct HeadlessSnapshot {
	level_type level;
	word checkpoint;
	word upside_down;
	word drawn_room;
	word current_level;
	word next_level;
	word next_room;
	word different_room;
	word exit_room_timer;
	short mobs_count;
	mob_type mobs[14];
	short trobs_count;
	trob_type trobs[TROBS_MAX];
	word leveldoor_open;
	char_type Kid;
	word hitp_curr;
	word hitp_max;
	word hitp_beg_lev;
	word grab_timer;
	word holding_sword;
	short united_with_shadow;
	word have_sword;
	word kid_sword_strike;
	short pickup_obj_type;
	word offguard;
	char_type Guard;
	char_type Char;
	char_type Opp;
	word guardhp_curr;
	word guardhp_max;
	word demo_index;
	word demo_time;
	word curr_guard_color;
	word guard_notice_timer;
	word guard_skill;
	word shadow_initialized;
	word guard_refrac;
	word justblocked;
	word droppedout;
	short resurrect_time;
	short knock;
	short jumped_through_mirror;
	short roomleave_result;
	word seamless;
	sbyte curr_row_coll_room[10];
	byte curr_row_coll_flags[10];
	sbyte below_row_coll_room[10];
	byte below_row_coll_flags[10];
	sbyte above_row_coll_room[10];
	byte above_row_coll_flags[10];
	short prev_collision_row;
	byte flash_color;
	word flash_time;
	word need_level1_music;
	short is_screaming;
	short is_feather_fall;
	word last_loose_sound;
	dword random_seed;
	short rem_min;
	word rem_tick;
	sbyte control_x;
	sbyte control_y;
	sbyte control_shift;
	sbyte control_forward;
	sbyte control_backward;
	sbyte control_up;
	sbyte control_down;
	sbyte control_shift2;
	sbyte ctrl1_forward;
	sbyte ctrl1_backward;
	sbyte ctrl1_up;
	sbyte ctrl1_down;
	sbyte ctrl1_shift2;
	word text_time_total;
	word text_time_remaining;
	word is_show_time;
	word is_restart_level;
	short hitp_delta;
	short guardhp_delta;
	word is_guard_notice;
	word can_guard_see_kid;
	word super_jump_fall;
	word super_jump_timer;
	word super_jump_room;
	word super_jump_col;
	word super_jump_row;
	byte torch_colors[24 + 1][30];
	dword curr_tick;
	word need_redraw_because_flipped;
	short start_level;
	byte key_states[SDL_NUM_SCANCODES];
} HeadlessSnapshot;

typedef char check_torch_colors_size[
	(sizeof(((HeadlessSnapshot*)0)->torch_colors) == sizeof(torch_colors)) ? 1 : -1
];

static void enforce_authentic_1989_defaults(void) {
	custom_saved = custom_defaults;
	custom = &custom_saved;
	use_fixes_and_enhancements = 0;
	turn_fixes_and_enhancements_on_off(0);
	enable_copyprot = 0;
	enable_quicksave = 1;
	enable_quicksave_penalty = 0;
	is_sound_on = 0;
	enable_music = 0;
	digi_unavailable = 1;
	is_joyst_mode = 0;
	is_keyboard_mode = 1;
	is_blind_mode = 0;
	cheats_enabled = 0;
#ifdef USE_DEBUG_CHEATS
	debug_cheats_enabled = 0;
#endif
	demo_mode = 0;
	custom->start_hitp = 3;
	custom->have_sword_from_level = 2;
	custom->start_minutes_left = 60;
	custom->start_ticks_left = 719;
}

static bool dir_exists(const char* path) {
	struct stat st;
	return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

int pop_init(const char* data_dir) {
	if (g_headless_initialized) {
		return 0;
	}

	setenv("SDL_VIDEODRIVER", "dummy", 1);
	setenv("SDL_AUDIODRIVER", "dummy", 1);

	char root_dir[POP_MAX_PATH];
	if (data_dir != NULL && data_dir[0] != '\0') {
		char levels_probe[POP_MAX_PATH];
		snprintf(levels_probe, sizeof(levels_probe), "%s/LEVELS", data_dir);
		if (dir_exists(levels_probe)) {
			// Passed the data/ subdir directly; parent is SDLPoP root.
			snprintf(root_dir, sizeof(root_dir), "%s", data_dir);
			size_t len = strlen(root_dir);
			while (len > 1 && root_dir[len - 1] == '/') {
				root_dir[--len] = '\0';
			}
			char* slash = strrchr(root_dir, '/');
			if (slash != NULL && slash != root_dir) {
				*slash = '\0';
			} else if (slash == root_dir) {
				root_dir[1] = '\0';
			} else {
				snprintf(root_dir, sizeof(root_dir), ".");
			}
		} else {
			snprintf(root_dir, sizeof(root_dir), "%s", data_dir);
			size_t len = strlen(root_dir);
			while (len > 1 && root_dir[len - 1] == '/') {
				root_dir[--len] = '\0';
			}
		}
	} else {
		snprintf(root_dir, sizeof(root_dir), ".");
	}

	snprintf(exe_dir, sizeof(exe_dir), "%s", root_dir);
	found_exe_dir = true;
	snprintf(g_arg0, sizeof(g_arg0), "%s/prince", root_dir);
	g_argc = 2;
	g_argv = g_headless_argv;

	enforce_authentic_1989_defaults();
	is_validate_mode = 0;

	parse_grmode();
#ifdef HAVE_SDL2_IMAGE
	IMG_Init(IMG_INIT_PNG);
#endif
	current_target_surface = rect_sthg(onscreen_surface_, &screen_rect);
	set_hc_pal();
	init_copyprot_dialog();
	apply_seqtbl_patches();
	init_timer(BASE_FPS);

	dathandle = open_dat("PRINCE.DAT", 'G');
	doorlink1_ad = level.doorlinks1;
	doorlink2_ad = level.doorlinks2;
	random_seed = 1;
	seed_was_init = 1;
	prandom(1);

	if (graphics_mode == gmMcgaVga) {
		guard_palettes = (byte*)load_from_opendats_alloc(10, "bin", NULL, NULL);
		set_pal(12, 0x38, 0x00, 0x0C);
		set_pal(6, 0x30, 0x26, 0x14);
		level_var_palettes = load_from_opendats_alloc(20, "bin", NULL, NULL);
	}

	chtab_addrs[id_chtab_0_sword] = load_sprites_from_file(700, 1 << 2, 1);
	chtab_addrs[id_chtab_1_flameswordpotion] = load_sprites_from_file(150, 1 << 3, 1);
	close_dat(dathandle);
	dathandle = NULL;

	if (offscreen_surface != NULL) {
		free_surface(offscreen_surface);
		offscreen_surface = NULL;
	}
	offscreen_surface = make_offscreen_buffer(&rect_top);
	load_kid_sprite();
	current_level = (word)-1;
	g_sprites_rendered = (g_render_enabled != 0);

	g_headless_initialized = true;
	return 0;
}

int pop_reset(int level_number) {
	if (!g_headless_initialized) {
		return -1;
	}
	if (level_number < 1 || level_number > 14) {
		return -2;
	}

	enforce_authentic_1989_defaults();

	text_time_remaining = 0;
	text_time_total = 0;
	is_show_time = 0;
	checkpoint = 0;
	upside_down = 0;
	resurrect_time = 0;
	knock = 0;
	jumped_through_mirror = 0;
	roomleave_result = 0;
	seamless = 0;
	is_restart_level = 0;
	is_paused = 0;
	is_cutscene = 0;
	is_ending_sequence = false;
	need_full_redraw = 0;
	need_redraw_because_flipped = 0;
	rem_min = custom->start_minutes_left;
	rem_tick = custom->start_ticks_left;
	hitp_beg_lev = custom->start_hitp;
	need_level1_music = (level_number == custom->intro_music_level);
	memset(key_states, 0, sizeof(key_states));
	memset(&table_counts, 0, sizeof(table_counts));
	drects_count = 0;

	if (level_number != (int)current_level || (g_render_enabled && !g_sprites_rendered)) {
		load_lev_spr(level_number);
	} else {
		current_level = next_level = (word)level_number;
	}
	start_level = (short)level_number;

	load_level();
	pos_guards();
	clear_coll_rooms();
	clear_saved_ctrl();
	drawn_room = 0;
	mobs_count = 0;
	trobs_count = 0;
	next_sound = -1;
	holding_sword = 0;
	grab_timer = 0;
	can_guard_see_kid = 0;
	united_with_shadow = 0;
	flash_time = 0;
	leveldoor_open = 0;
	demo_index = 0;
	demo_time = 0;
	guardhp_curr = 0;
	guardhp_max = 0;
	hitp_delta = 0;
	guardhp_delta = 0;
	Guard.charid = charid_2_guard;
	Guard.direction = dir_56_none;

	do_startpos();
	have_sword = (level_number == 0 || level_number >= custom->have_sword_from_level);
	find_start_level_door();

	next_room = Kid.room;
	check_the_end();
	different_room = 0;
	exit_room_timer = 2;
	reset_timer(timer_1);
	curr_tick = 0;

	if (g_render_enabled) {
		if (custom->tbl_level_type[current_level]) {
			gen_palace_wall_colors();
		}
		draw_rect(&screen_rect, color_0_black);
		show_level();
		redraw_screen(1);
		draw_kid_hp(hitp_curr, hitp_max);
		update_screen();
	}

	return 0;
}

int pop_step(int in_x, int in_y, int in_shift) {
	if (!g_headless_initialized) {
		return -1;
	}

	memset(key_states, 0, sizeof(key_states));
	if (in_x < 0) {
		key_states[SDL_SCANCODE_LEFT] = KEYSTATE_HELD;
	} else if (in_x > 0) {
		key_states[SDL_SCANCODE_RIGHT] = KEYSTATE_HELD;
	}
	if (in_y < 0) {
		key_states[SDL_SCANCODE_UP] = KEYSTATE_HELD;
	} else if (in_y > 0) {
		key_states[SDL_SCANCODE_DOWN] = KEYSTATE_HELD;
	}
	if (in_shift != 0) {
		key_states[SDL_SCANCODE_LSHIFT] = KEYSTATE_HELD;
	}

	guardhp_delta = 0;
	hitp_delta = 0;
	timers();
	play_frame();
	++curr_tick;

	if (is_restart_level) {
		is_restart_level = 0;
		return 2;  // restarted
	}

	if (next_level != current_level) {
		return 1;  // level completed
	}

	if (g_render_enabled) {
		draw_game_frame();
		flash_if_hurt();
		remove_flash_if_hurt();
		update_screen();
		if (is_restart_level) {
			is_restart_level = 0;
			return 2;
		}
		return 0;
	}

	// Apply the non-visual side-effects of draw_game_frame() so room transitions,
	// exit_room_timer, mirror teleport (Level 4), and text_time_remaining match SDLPoP.
	// Reset draw tables each tick just like draw_game_frame() so check_mirror()'s
	// add_objtable(4) cannot accumulate and trigger an ObjTable Overflow dialog.
	memset(&table_counts, 0, sizeof(table_counts));
	drects_count = 0;
	if (need_full_redraw) {
		need_full_redraw = 0;
		different_room = 0;
		exit_room_timer = 2;
		check_mirror();
	} else if (different_room) {
		drawn_room = next_room;
		different_room = 0;
		exit_room_timer = 2;
		check_mirror();
	} else if (need_redraw_because_flipped) {
		need_redraw_because_flipped = 0;
		different_room = 0;
		exit_room_timer = 2;
		check_mirror();
	} else {
		check_mirror();
	}

	if (text_time_remaining == 1) {
		text_time_remaining = 0;
	} else if (text_time_remaining != 0 && text_time_total != 1188) {
		--text_time_remaining;
	}

	return 0;
}

static void fill_char_state(PopCharState* dst, const char_type* src) {
	dst->frame = src->frame;
	dst->x = src->x;
	dst->y = src->y;
	dst->direction = src->direction;
	dst->curr_col = src->curr_col;
	dst->curr_row = src->curr_row;
	dst->action = src->action;
	dst->fall_x = src->fall_x;
	dst->fall_y = src->fall_y;
	dst->room = src->room;
	dst->repeat = src->repeat;
	dst->charid = src->charid;
	dst->sword = src->sword;
	dst->alive = src->alive;
	dst->curr_seq = src->curr_seq;
}

int pop_get_state(PopState* out) {
	if (!g_headless_initialized || out == NULL) {
		return -1;
	}
	memset(out, 0, sizeof(*out));
	out->level = (int16_t)current_level;
	out->drawn_room = (int16_t)drawn_room;
	out->have_sword = (int16_t)have_sword;
	out->hitp_curr = (int16_t)hitp_curr;
	out->hitp_max = (int16_t)hitp_max;
	out->guardhp_curr = (int16_t)guardhp_curr;
	out->next_level = (int16_t)next_level;
	out->level_completed = (next_level != current_level) ? 1 : 0;
	out->is_feather_fall = (int16_t)is_feather_fall;

	fill_char_state(&out->kid, &Kid);
	fill_char_state(&out->guard, &Guard);

	int room = (int)drawn_room;
	if (room >= 1 && room <= 24) {
		const link_type* links = &level.roomlinks[room - 1];
		out->room_links[0] = links->left;
		out->room_links[1] = links->right;
		out->room_links[2] = links->up;
		out->room_links[3] = links->down;

		int off = 30 * (room - 1);
		memcpy(out->curr_fg, &level.fg[off], 30);
		memcpy(out->curr_bg, &level.bg[off], 30);

		if (links->up >= 1 && links->up <= 24) {
			int uoff = 30 * (links->up - 1) + 20;
			memcpy(out->above_bottom_fg, &level.fg[uoff], 10);
			memcpy(out->above_bottom_bg, &level.bg[uoff], 10);
		}
		if (links->down >= 1 && links->down <= 24) {
			int doff = 30 * (links->down - 1);
			memcpy(out->below_top_fg, &level.fg[doff], 10);
			memcpy(out->below_top_bg, &level.bg[doff], 10);
		}
		if (links->left >= 1 && links->left <= 24) {
			int loff = 30 * (links->left - 1);
			for (int r = 0; r < 3; ++r) {
				out->left_edge_fg[r] = level.fg[loff + 10 * r + 9];
				out->left_edge_bg[r] = level.bg[loff + 10 * r + 9];
			}
		}
		if (links->right >= 1 && links->right <= 24) {
			int roff = 30 * (links->right - 1);
			for (int r = 0; r < 3; ++r) {
				out->right_edge_fg[r] = level.fg[roff + 10 * r];
				out->right_edge_bg[r] = level.bg[roff + 10 * r];
			}
		}
	}

	return 0;
}

int pop_snapshot_size(void) {
	return (int)sizeof(HeadlessSnapshot);
}

int pop_save_snapshot(void* buf, int buf_size) {
	if (!g_headless_initialized || buf == NULL || buf_size < (int)sizeof(HeadlessSnapshot)) {
		return -1;
	}
	HeadlessSnapshot* s = (HeadlessSnapshot*)buf;
	s->level = level;
	s->checkpoint = checkpoint;
	s->upside_down = upside_down;
	s->drawn_room = drawn_room;
	s->current_level = current_level;
	s->next_level = next_level;
	s->next_room = next_room;
	s->different_room = different_room;
	s->exit_room_timer = exit_room_timer;
	s->mobs_count = mobs_count;
	memcpy(s->mobs, mobs, sizeof(mobs));
	s->trobs_count = trobs_count;
	memcpy(s->trobs, trobs, sizeof(trobs));
	s->leveldoor_open = leveldoor_open;
	s->Kid = Kid;
	s->hitp_curr = hitp_curr;
	s->hitp_max = hitp_max;
	s->hitp_beg_lev = hitp_beg_lev;
	s->grab_timer = grab_timer;
	s->holding_sword = holding_sword;
	s->united_with_shadow = united_with_shadow;
	s->have_sword = have_sword;
	s->kid_sword_strike = kid_sword_strike;
	s->pickup_obj_type = pickup_obj_type;
	s->offguard = offguard;
	s->Guard = Guard;
	s->Char = Char;
	s->Opp = Opp;
	s->guardhp_curr = guardhp_curr;
	s->guardhp_max = guardhp_max;
	s->demo_index = demo_index;
	s->demo_time = demo_time;
	s->curr_guard_color = curr_guard_color;
	s->guard_notice_timer = guard_notice_timer;
	s->guard_skill = guard_skill;
	s->shadow_initialized = shadow_initialized;
	s->guard_refrac = guard_refrac;
	s->justblocked = justblocked;
	s->droppedout = droppedout;
	s->resurrect_time = resurrect_time;
	s->knock = knock;
	s->jumped_through_mirror = jumped_through_mirror;
	s->roomleave_result = roomleave_result;
	s->seamless = seamless;
	memcpy(s->curr_row_coll_room, curr_row_coll_room, sizeof(curr_row_coll_room));
	memcpy(s->curr_row_coll_flags, curr_row_coll_flags, sizeof(curr_row_coll_flags));
	memcpy(s->below_row_coll_room, below_row_coll_room, sizeof(below_row_coll_room));
	memcpy(s->below_row_coll_flags, below_row_coll_flags, sizeof(below_row_coll_flags));
	memcpy(s->above_row_coll_room, above_row_coll_room, sizeof(above_row_coll_room));
	memcpy(s->above_row_coll_flags, above_row_coll_flags, sizeof(above_row_coll_flags));
	s->prev_collision_row = prev_collision_row;
	s->flash_color = flash_color;
	s->flash_time = flash_time;
	s->need_level1_music = need_level1_music;
	s->is_screaming = is_screaming;
	s->is_feather_fall = is_feather_fall;
	s->last_loose_sound = last_loose_sound;
	s->random_seed = random_seed;
	s->rem_min = rem_min;
	s->rem_tick = rem_tick;
	s->control_x = control_x;
	s->control_y = control_y;
	s->control_shift = control_shift;
	s->control_forward = control_forward;
	s->control_backward = control_backward;
	s->control_up = control_up;
	s->control_down = control_down;
	s->control_shift2 = control_shift2;
	s->ctrl1_forward = ctrl1_forward;
	s->ctrl1_backward = ctrl1_backward;
	s->ctrl1_up = ctrl1_up;
	s->ctrl1_down = ctrl1_down;
	s->ctrl1_shift2 = ctrl1_shift2;
	s->text_time_total = text_time_total;
	s->text_time_remaining = text_time_remaining;
	s->is_show_time = is_show_time;
	s->is_restart_level = is_restart_level;
	s->hitp_delta = hitp_delta;
	s->guardhp_delta = guardhp_delta;
	s->is_guard_notice = is_guard_notice;
	s->can_guard_see_kid = can_guard_see_kid;
	s->super_jump_fall = super_jump_fall;
	s->super_jump_timer = super_jump_timer;
	s->super_jump_room = super_jump_room;
	s->super_jump_col = super_jump_col;
	s->super_jump_row = super_jump_row;
	memcpy(s->torch_colors, torch_colors, sizeof(torch_colors));
	s->curr_tick = curr_tick;
	s->need_redraw_because_flipped = need_redraw_because_flipped;
	s->start_level = start_level;
	memcpy(s->key_states, key_states, sizeof(key_states));
	return (int)sizeof(HeadlessSnapshot);
}

int pop_load_snapshot(const void* buf, int buf_size) {
	if (!g_headless_initialized || buf == NULL || buf_size < (int)sizeof(HeadlessSnapshot)) {
		return -1;
	}
	const HeadlessSnapshot* s = (const HeadlessSnapshot*)buf;
	word prev_level = current_level;
	free_peels();

	level = s->level;
	checkpoint = s->checkpoint;
	upside_down = s->upside_down;
	drawn_room = s->drawn_room;
	current_level = s->current_level;
	next_level = s->next_level;
	next_room = s->next_room;
	different_room = s->different_room;
	exit_room_timer = s->exit_room_timer;
	mobs_count = s->mobs_count;
	if (mobs_count < 0) mobs_count = 0;
	if (mobs_count > 14) mobs_count = 14;
	memcpy(mobs, s->mobs, sizeof(mobs));
	trobs_count = s->trobs_count;
	if (trobs_count < 0) trobs_count = 0;
	if (trobs_count > TROBS_MAX) trobs_count = TROBS_MAX;
	memcpy(trobs, s->trobs, sizeof(trobs));
	leveldoor_open = s->leveldoor_open;
	Kid = s->Kid;
	hitp_curr = s->hitp_curr;
	hitp_max = s->hitp_max;
	hitp_beg_lev = s->hitp_beg_lev;
	grab_timer = s->grab_timer;
	holding_sword = s->holding_sword;
	united_with_shadow = s->united_with_shadow;
	have_sword = s->have_sword;
	kid_sword_strike = s->kid_sword_strike;
	pickup_obj_type = s->pickup_obj_type;
	offguard = s->offguard;
	Guard = s->Guard;
	Char = s->Char;
	Opp = s->Opp;
	guardhp_curr = s->guardhp_curr;
	guardhp_max = s->guardhp_max;
	demo_index = s->demo_index;
	demo_time = s->demo_time;
	curr_guard_color = s->curr_guard_color;
	guard_notice_timer = s->guard_notice_timer;
	guard_skill = s->guard_skill;
	shadow_initialized = s->shadow_initialized;
	guard_refrac = s->guard_refrac;
	justblocked = s->justblocked;
	droppedout = s->droppedout;
	resurrect_time = s->resurrect_time;
	knock = s->knock;
	jumped_through_mirror = s->jumped_through_mirror;
	roomleave_result = s->roomleave_result;
	seamless = s->seamless;
	memcpy(curr_row_coll_room, s->curr_row_coll_room, sizeof(curr_row_coll_room));
	memcpy(curr_row_coll_flags, s->curr_row_coll_flags, sizeof(curr_row_coll_flags));
	memcpy(below_row_coll_room, s->below_row_coll_room, sizeof(below_row_coll_room));
	memcpy(below_row_coll_flags, s->below_row_coll_flags, sizeof(below_row_coll_flags));
	memcpy(above_row_coll_room, s->above_row_coll_room, sizeof(above_row_coll_room));
	memcpy(above_row_coll_flags, s->above_row_coll_flags, sizeof(above_row_coll_flags));
	prev_collision_row = s->prev_collision_row;
	flash_color = s->flash_color;
	flash_time = s->flash_time;
	need_level1_music = s->need_level1_music;
	is_screaming = s->is_screaming;
	is_feather_fall = s->is_feather_fall;
	last_loose_sound = s->last_loose_sound;
	random_seed = s->random_seed;
	rem_min = s->rem_min;
	rem_tick = s->rem_tick;
	control_x = s->control_x;
	control_y = s->control_y;
	control_shift = s->control_shift;
	control_forward = s->control_forward;
	control_backward = s->control_backward;
	control_up = s->control_up;
	control_down = s->control_down;
	control_shift2 = s->control_shift2;
	ctrl1_forward = s->ctrl1_forward;
	ctrl1_backward = s->ctrl1_backward;
	ctrl1_up = s->ctrl1_up;
	ctrl1_down = s->ctrl1_down;
	ctrl1_shift2 = s->ctrl1_shift2;
	text_time_total = s->text_time_total;
	text_time_remaining = s->text_time_remaining;
	is_show_time = s->is_show_time;
	is_restart_level = s->is_restart_level;
	hitp_delta = s->hitp_delta;
	guardhp_delta = s->guardhp_delta;
	is_guard_notice = s->is_guard_notice;
	can_guard_see_kid = s->can_guard_see_kid;
	super_jump_fall = s->super_jump_fall;
	super_jump_timer = s->super_jump_timer;
	super_jump_room = s->super_jump_room;
	super_jump_col = s->super_jump_col;
	super_jump_row = s->super_jump_row;
	memcpy(torch_colors, s->torch_colors, sizeof(torch_colors));
	curr_tick = s->curr_tick;
	need_redraw_because_flipped = s->need_redraw_because_flipped;
	start_level = s->start_level;
	memcpy(key_states, s->key_states, sizeof(key_states));

	if (current_level != prev_level && current_level >= 1 && current_level <= 14) {
		word saved_guard_color = curr_guard_color;
		word saved_next_level = next_level;
		load_lev_spr(current_level);
		curr_guard_color = saved_guard_color;
		next_level = saved_next_level;
	}
	load_room_links();
	loadkid_and_opp();
	if (g_render_enabled) {
		need_full_redraw = 1;
		draw_game_frame();
		update_screen();
	}
	return 0;
}

void pop_set_render_enabled(int enabled) {
	g_render_enabled = (enabled != 0) ? 1 : 0;
	if (!g_render_enabled) {
		g_sprites_rendered = false;
		return;
	}
	if (g_render_enabled && g_headless_initialized) {
		if (!g_sprites_rendered) {
			if (hc_font.chtab == NULL) {
				load_font();
			}
			if (chtab_addrs[id_chtab_0_sword] == NULL || chtab_addrs[id_chtab_1_flameswordpotion] == NULL) {
				dathandle = open_dat("PRINCE.DAT", 'G');
				if (dathandle != NULL) {
					if (chtab_addrs[id_chtab_0_sword] == NULL) {
						chtab_addrs[id_chtab_0_sword] = load_sprites_from_file(700, 1 << 2, 1);
					}
					if (chtab_addrs[id_chtab_1_flameswordpotion] == NULL) {
						chtab_addrs[id_chtab_1_flameswordpotion] = load_sprites_from_file(150, 1 << 3, 1);
					}
					close_dat(dathandle);
					dathandle = NULL;
				}
			}
			load_kid_sprite();
			if (current_level >= 1 && current_level <= 14) {
				if (chtab_addrs[id_chtab_6_environment] == NULL) {
					load_lev_spr(current_level);
				} else if (custom->tbl_level_type[current_level]) {
					gen_palace_wall_colors();
				}
			}
			g_sprites_rendered = true;
		}
		if (current_level >= 1 && current_level <= 14) {
			need_full_redraw = 1;
		}
	}
}

void pop_shutdown(void) {
	if (!g_headless_initialized) {
		return;
	}
	free_all_chtabs_from(0);
	if (hc_font.chtab != NULL) {
		free_chtab(hc_font.chtab);
		hc_font.chtab = NULL;
	}
	if (offscreen_surface != NULL) {
		free_surface(offscreen_surface);
		offscreen_surface = NULL;
	}
	if (onscreen_surface_ != NULL) {
		free_surface(onscreen_surface_);
		onscreen_surface_ = NULL;
	}
	if (guard_palettes != NULL) {
		free(guard_palettes);
		guard_palettes = NULL;
	}
	if (level_var_palettes != NULL) {
		free(level_var_palettes);
		level_var_palettes = NULL;
	}
	current_level = (word)-1;
	g_sprites_rendered = false;
	g_headless_initialized = false;
#ifdef HAVE_SDL2_IMAGE
	IMG_Quit();
#endif
	SDL_Quit();
}

int pop_get_framebuffer(uint8_t* out_rgb, int max_bytes, int* out_w, int* out_h) {
	if (!g_headless_initialized || onscreen_surface_ == NULL) {
		return -1;
	}
	int w = onscreen_surface_->w;
	int h = onscreen_surface_->h;
	if (out_w != NULL) {
		*out_w = w;
	}
	if (out_h != NULL) {
		*out_h = h;
	}
	int needed = w * h * 3;
	if (out_rgb == NULL || max_bytes < needed) {
		return -2;
	}
	if (SDL_MUSTLOCK(onscreen_surface_)) {
		if (SDL_LockSurface(onscreen_surface_) != 0) {
			return -3;
		}
	}
	int rc = 0;
	const SDL_PixelFormat* fmt = onscreen_surface_->format;
	if (fmt->BytesPerPixel == 1 && fmt->palette != NULL) {
		const SDL_Color* colors = fmt->palette->colors;
		int ncolors = fmt->palette->ncolors;
		for (int y = 0; y < h; ++y) {
			const uint8_t* src = (const uint8_t*)onscreen_surface_->pixels + y * onscreen_surface_->pitch;
			uint8_t* dst = out_rgb + y * w * 3;
			for (int x = 0; x < w; ++x) {
				uint8_t idx = src[x];
				if (idx < ncolors) {
					dst[x * 3 + 0] = colors[idx].r;
					dst[x * 3 + 1] = colors[idx].g;
					dst[x * 3 + 2] = colors[idx].b;
				} else {
					dst[x * 3 + 0] = 0;
					dst[x * 3 + 1] = 0;
					dst[x * 3 + 2] = 0;
				}
			}
		}
	} else {
		if (SDL_ConvertPixels(
				w, h, fmt->format, onscreen_surface_->pixels,
				onscreen_surface_->pitch, SDL_PIXELFORMAT_RGB24,
				out_rgb, w * 3) != 0) {
			rc = -4;
		}
	}
	if (SDL_MUSTLOCK(onscreen_surface_)) {
		SDL_UnlockSurface(onscreen_surface_);
	}
	return (rc == 0) ? needed : rc;
}
