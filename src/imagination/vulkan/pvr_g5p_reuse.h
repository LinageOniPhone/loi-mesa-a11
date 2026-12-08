/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): submit-time reuse instead of per-submit kernel work.
 *
 * What a vkQueueSubmit used to create and destroy every time:
 *  - its command stream blocks: one 4 KiB BO each (pvr_csb_buffer_extend()),
 *    created, CPU-mapped and GPU-mapped while recording, unmapped and closed
 *    at the command buffer's reset (7 kernel calls per block). On the A9 every
 *    GPU unmap also moves the MMU tag of every loaded VM slot, so the next job
 *    of every client starts with its TLB dropped;
 *  - its job syncobjs (create + destroy per job and per merged wait), and the
 *    null job's merge syncobj.
 *
 * Apple (iOS 16 IOGPU.framework): command buffer storage comes from a
 * device-wide pool (IOGPUMetalCommandBufferStoragePoolCreateStorage) and goes
 * back to it from the completion handler,
 * -[IOGPUMetalCommandBuffer didCompleteWithStartTime:endTime:error:] ->
 * IOGPUMetalCommandBufferStorageDealloc -> ...StorageReset +
 * ...StoragePoolReturnStorage: the memory is reused only once the GPU is done
 * with it, never at the app's say.
 *
 * Here:
 *  - Stamps. Each queue owns one timeline syncobj. Every GPU job it submits
 *    (render, compute, query) also signals the next point of it, as one more
 *    sync op of the same SUBMIT_JOBS ioctl. A queue's points only grow, so the
 *    timeline's value is the point up to which all its jobs have completed.
 *    A command buffer records, per queue, the last point its jobs signal.
 *  - Command stream blocks. A primary command buffer's blocks, when it is reset
 *    or freed, go to the device's pending list with those points. They become
 *    free for reuse only after a query (one ioctl for all queues) shows every
 *    point reached; a never-submitted buffer's blocks are free at once. With no
 *    free block, a fresh one is allocated: reuse never waits. A reused block
 *    is zeroed, so the GPU sees exactly what a new BO holds. Secondary command
 *    buffers (linked from primaries) keep the plain free.
 *  - Syncs. The queue's job syncs are returned to a pool and reset together
 *    (one ioctl) before reuse, back to the state vk_sync_create() gives.
 *
 * PVR_G5P_REUSE=0 turns all of it off (pvr_g5p_reuse_option()).
 */

#ifndef PVR_G5P_REUSE_H
#define PVR_G5P_REUSE_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "pvr_limits.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "winsys/pvr_winsys.h"

struct pvr_bo;
struct pvr_csb;
struct pvr_device;
struct pvr_queue;
struct vk_sync;

/* free + pending command stream blocks kept at most (pending ones are kept
 * whatever the count: the GPU may still read them) */
#define PVR_G5P_REUSE_BLOCK_CAP 512
#define PVR_G5P_REUSE_SYNC_CAP 64
/* syncs reset together, at least */
#define PVR_G5P_REUSE_SYNC_BATCH 32

struct pvr_g5p_reuse {
   simple_mtx_t mtx; /* blocks and stamps */
   struct list_head free_blocks; /* struct pvr_bo, by link */
   struct list_head pending;     /* struct pvr_g5p_retired */
   uint32_t free_count, pending_count;
   /* each queue's stamp timeline (0: none) and its last queried value */
   uint32_t stamp_syncobj[PVR_MAX_QUEUES];
   uint64_t completed[PVR_MAX_QUEUES];

   simple_mtx_t sync_mtx;
   struct vk_sync *clean_syncs[PVR_G5P_REUSE_SYNC_CAP];
   struct vk_sync *dirty_syncs[PVR_G5P_REUSE_SYNC_CAP];
   uint32_t nclean, ndirty;

   /* PVR_G5P_REUSE_STATS=1: printed at device destruction */
   bool stats;
   uint64_t block_reused, block_fresh, block_queries, block_freed;
   uint64_t sync_reused, sync_fresh, sync_resets;
};

void pvr_g5p_reuse_init(struct pvr_device *device);
void pvr_g5p_reuse_finish(struct pvr_device *device);

/* stamps */
VkResult pvr_g5p_queue_stamp_init(struct pvr_device *device, struct pvr_queue *queue, uint32_t index);
void pvr_g5p_queue_stamp_finish(struct pvr_device *device, struct pvr_queue *queue);
/* the stamp the queue's next GPU job signals ({0} without reuse); after the
 * job was submitted, pvr_g5p_queue_stamp_issued() makes it the queue's last */
struct pvr_winsys_stamp pvr_g5p_queue_stamp_next(const struct pvr_queue *queue);
void pvr_g5p_queue_stamp_issued(struct pvr_queue *queue, struct pvr_winsys_stamp stamp);

/* command stream blocks */
VkResult pvr_g5p_csb_block_alloc(struct pvr_device *device, struct pvr_bo **bo_out);
/* Gives up a command buffer's control stream: its blocks go pending until
 * every point of retire[] (per queue, 0: not submitted there) is reached.
 * Leaves the csb finished, as pvr_csb_finish() does. */
void pvr_g5p_csb_retire(struct pvr_device *device, struct pvr_csb *csb,
                        const uint64_t retire[PVR_MAX_QUEUES]);

/* syncs: as vk_sync_create(device's sync type, binary, 0) / vk_sync_destroy()
 * for syncs no one else holds */
VkResult pvr_g5p_sync_get(struct pvr_device *device, struct vk_sync **sync_out);
void pvr_g5p_sync_put(struct pvr_device *device, struct vk_sync *sync);

#endif /* PVR_G5P_REUSE_H */
