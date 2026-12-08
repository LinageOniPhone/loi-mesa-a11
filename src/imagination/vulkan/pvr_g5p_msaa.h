/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): 4x multisampling. What a 4-sample render changes
 * against a one-sample one, as the iPadOS driver's 4x passes do (our iOS
 * captures msaa4-store and msaa4-resolve, 2026-11-01). The kernel
 * (a9/gpu-msaa) writes the render target's AA words from the pass's
 * samples, flags and positions; userspace writes the PBE words, the
 * end-of-tile program's emit, the fragment DOUTU sample rate and the draw's
 * user pass.
 *
 * The functions without PVR_PER_ARCH are plain arithmetic (no driver
 * objects), checked by a host test against the captured words.
 */

#ifndef PVR_G5P_MSAA_H
#define PVR_G5P_MSAA_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

/* What a render's streams say about its samples (pvr_arch_g5p.c): the
 * sample positions and the resolve flag; the sample count itself is the
 * HWRT dataset's. Zero keeps the one-sample pass. */
#define PVR_G5P_MSAA_FLAG_RESOLVE (1u << 0)
struct pvr_g5p_msaa_words {
   uint32_t samples;
   uint32_t flags;
   uint64_t positions;
};

/* Vulkan's standard 4x pattern (6,2) (14,6) (2,10) (10,14) in 1/16 pixel,
 * packed x0 | y0 << 4 | x1 << 8 | ... (the captured record's positions,
 * which the kernel writes to PPP_MULTISAMPLECTL and the 3D's positions) */
uint64_t pvr_g5p_msaa_positions(uint32_t samples);

/* The pass fields of a render with `samples` samples; resolve: the PBE
 * averages the samples into a one-sample target at the end of each tile */
struct pvr_g5p_msaa_words pvr_g5p_msaa_pass(uint32_t samples, bool resolve);

/* The framebuffer sample counts: 1 and 4 */
VkSampleCountFlags pvr_g5p_msaa_sample_counts(void);

/* A 4-sample colour image: one 16-byte element of four samples per pixel in
 * Morton order (y in bit 0) over power-of-two sides, sample s at s * cpp
 * (the captured 64x64 store surface, all 16384 samples). Returns the size,
 * or 0 for a format without 4-byte samples. */
uint64_t pvr_g5p_msaa_layout(uint32_t width, uint32_t height, uint32_t cpp);
uint64_t pvr_g5p_msaa_sample_offset(uint32_t width, uint32_t height, uint32_t cpp, uint32_t x,
                                    uint32_t y, uint32_t s);

/* PBE words (the three qwords g5p_pbe_encode() makes for a one-sample
 * linear target, key = the format's PBE key):
 * - the multisample store: image layout 4 (2D multisample) with the
 *   twiddled bit, the pixel extent, no stride (captured q0
 *   0x00007e01fb05050c for 64x64 BGRA8);
 * - the resolve: the one-sample target's words with q2 bit 42 (captured
 *   dword 5 0x400). */
void pvr_g5p_msaa_pbe_store(uint64_t q[3], uint32_t key, uint64_t va, uint32_t width, uint32_t height,
                            bool srgb);
void pvr_g5p_msaa_pbe_resolve(uint64_t q[3]);
/* The texture state the 4x LOAD background samples (the 2D-multisample fetch, g5p_usc.h
 * G5P_TEX_2D_MS): the store's surface, W x H pixels, layout 4 twiddled and q0 bit 55, no PBE bit
 * (Apple's 4x colour load of a 64x64 BGRA8 target differs from its PBE store words in exactly those
 * fields). */
void pvr_g5p_msaa_tex_state(uint64_t q[3], uint32_t key, uint64_t va, uint32_t width, uint32_t height, bool srgb);

/* The end-of-tile program of a 4x pass with `emits` (1..8) PBE entries:
 * g5p_mrt_eot_usc_mode(out, emits, false) with each store entry's emitpix
 * sample field set to 2 (1c 09) and each resolve entry kept at 1 (1c 05),
 * selected by bit k of `store_mask`. Matches Apple's A9 builtin EOT compiler
 * byte-for-byte for 1..4 colour targets with store, resolve, or
 * StoreAndMultisampleResolve (up to 8 emits). Returns its size (at most
 * G5P_MRT_EOT_USC_MAX bytes), or 0 on invalid inputs. */
unsigned pvr_g5p_msaa_eot_usc_mask(uint8_t *out, unsigned emits, uint8_t store_mask);
unsigned pvr_g5p_msaa_eot_usc(uint8_t *out);

/* A fragment-side DOUTU src0 (the background program's and the fragment
 * programs') at `samples`: sample rate src0[34:33] 2 at 4x (captured
 * 0x10... -> 0x14...) */
uint64_t pvr_g5p_msaa_doutu(uint64_t src0, uint32_t samples);

/* The draw's ISPCTL user pass: 15 at one sample, 7 at four */
uint32_t pvr_g5p_msaa_upass(uint32_t samples);

/* Resolve on the CPU (vkCmdResolveImage, and a STORE pass with a resolve
 * view): per byte (sum of the four samples + 2) / 4, as the GPU's resolve
 * (the captured 4096 resolved pixels, ties included). src is the 4-sample
 * layout above, dst a linear one-sample target with dst_stride bytes a row. */
void pvr_g5p_msaa_resolve_cpu(const uint8_t *src, uint8_t *dst, uint32_t dst_stride, uint32_t width,
                              uint32_t height, uint32_t cpp);

struct pvr_physical_device;
struct vk_properties;

/* pvr_g5p_image.c: the device's sample counts (4 for framebuffers when the
 * kernel takes 4-sample passes, 1 for sampled and storage images) and an
 * image format's (4 only for an attachment-only 2D optimal image of 4-byte
 * colour samples or a ZLS depth/stencil format) */
void pvr_g5p_msaa_limits(struct pvr_physical_device *pdevice, struct vk_properties *p);
/* the PBE resolves this colour attachment (pvr_g5p_image.c) */
bool pvr_g5p_msaa_pbe_resolvable(VkFormat format, uint32_t samples, VkResolveModeFlagBits mode);
void pvr_g5p_msaa_image_samples(struct pvr_physical_device *pdevice, const VkPhysicalDeviceImageFormatInfo2 *info,
                                VkImageTiling tiling, VkImageFormatProperties *props);

#ifdef PVR_PER_ARCH

struct pvr_cmd_buffer;
struct pvr_renderpass_hwsetup_render;

#define PVR_G5P_MSAA_MAX_TARGETS 4

/* Logical-target decomposition of a 4x render pass's end-of-tile surfaces:
 * each logical colour output t (0..outputs-1, matching mrt_idx) may have a
 * 4x store surface, a PBE resolve surface, or both (StoreAndMultisampleResolve,
 * in either eot_surfaces[] order). */
struct pvr_g5p_msaa_plan {
   unsigned outputs;
   unsigned emits;
   uint32_t color_att[PVR_G5P_MSAA_MAX_TARGETS];
   int8_t store_idx[PVR_G5P_MSAA_MAX_TARGETS];
   int8_t resolve_idx[PVR_G5P_MSAA_MAX_TARGETS];
};

bool PVR_PER_ARCH(g5p_msaa_build_plan)(const struct pvr_renderpass_hwsetup_render *hw_render,
                                       struct pvr_g5p_msaa_plan *plan);
unsigned PVR_PER_ARCH(g5p_colour_outputs)(const struct pvr_renderpass_hwsetup_render *hw_render);

/* job_init: refuses, by name, a multisample render this lane does not
 * build (1 and 4 samples; at 4: 1..4 colour targets, each stored, PBE
 * resolved, or stored and resolved in one end of tile). VK_SUCCESS at 1x. */
VkResult PVR_PER_ARCH(g5p_msaa_admit)(struct pvr_cmd_buffer *cmd_buffer,
                                      const struct pvr_renderpass_hwsetup_render *hw_render);

#   define pvr_arch_g5p_msaa_build_plan PVR_PER_ARCH(g5p_msaa_build_plan)
#   define pvr_arch_g5p_colour_outputs PVR_PER_ARCH(g5p_colour_outputs)
#   define pvr_arch_g5p_msaa_admit PVR_PER_ARCH(g5p_msaa_admit)

#endif /* PVR_PER_ARCH */

#endif /* PVR_G5P_MSAA_H */
