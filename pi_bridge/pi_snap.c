#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "bcm_host.h"

#ifndef ALIGN_UP
#define ALIGN_UP(x, y) (((x) + ((y) - 1)) & ~((y) - 1))
#endif

int main(int argc, char **argv) {
    const uint32_t width = 480;
    const uint32_t height = 270;
    const uint32_t pitch = ALIGN_UP(width * 3, 32);

    bcm_host_init();

    DISPMANX_DISPLAY_HANDLE_T display = vc_dispmanx_display_open(0);
    if (!display) {
        fprintf(stderr, "vc_dispmanx_display_open(0) failed\n");
        bcm_host_deinit();
        return 1;
    }

    uint32_t vc_image_ptr = 0;
    DISPMANX_RESOURCE_HANDLE_T resource = vc_dispmanx_resource_create(
        VC_IMAGE_RGB888, width, height, &vc_image_ptr);
    if (!resource) {
        fprintf(stderr, "vc_dispmanx_resource_create failed\n");
        vc_dispmanx_display_close(display);
        bcm_host_deinit();
        return 1;
    }

    int ret = vc_dispmanx_snapshot(display, resource, DISPMANX_NO_ROTATE);
    if (ret != 0) {
        fprintf(stderr, "vc_dispmanx_snapshot failed: %d\n", ret);
        vc_dispmanx_resource_delete(resource);
        vc_dispmanx_display_close(display);
        bcm_host_deinit();
        return 1;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)pitch * height);
    if (!buf) {
        fprintf(stderr, "malloc failed\n");
        vc_dispmanx_resource_delete(resource);
        vc_dispmanx_display_close(display);
        bcm_host_deinit();
        return 1;
    }

    VC_RECT_T rect;
    vc_dispmanx_rect_set(&rect, 0, 0, width, height);
    ret = vc_dispmanx_resource_read_data(resource, &rect, buf, pitch);
    if (ret != 0) {
        fprintf(stderr, "vc_dispmanx_resource_read_data failed: %d\n", ret);
        free(buf);
        vc_dispmanx_resource_delete(resource);
        vc_dispmanx_display_close(display);
        bcm_host_deinit();
        return 1;
    }

    printf("P6\n%u %u\n255\n", width, height);
    for (uint32_t y = 0; y < height; y++) {
        fwrite(buf + (size_t)y * pitch, 1, width * 3, stdout);
    }
    fflush(stdout);

    free(buf);
    vc_dispmanx_resource_delete(resource);
    vc_dispmanx_display_close(display);
    bcm_host_deinit();
    return 0;
}
