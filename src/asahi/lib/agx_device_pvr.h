/*
 * Copyright 2026 Orchard Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "agx_device.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const agx_device_ops_t agx_pvr_device_ops;

bool agx_pvr_is_g10p(int fd);
bool agx_pvr_open_device(struct agx_device *dev);
void agx_pvr_close_device(struct agx_device *dev);

uint32_t agx_pvr_create_command_queue(struct agx_device *dev,
                                      enum drm_asahi_priority priority);
int agx_pvr_destroy_command_queue(struct agx_device *dev, uint32_t queue_id);
uint64_t agx_pvr_get_gpu_timestamp(struct agx_device *dev);

void agx_pvr_get_va_layout(const struct agx_device *dev,
                           uint64_t *shader_base, uint64_t *shader_size,
                           uint64_t *user_start, uint64_t *user_size);

#ifdef __cplusplus
}
#endif
