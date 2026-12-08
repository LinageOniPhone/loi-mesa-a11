/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): submit-time reuse (pvr_g5p_reuse.h).
 */

#include "pvr_g5p_reuse.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_sync.h"

/* The command stream blocks retired by one command buffer, pending until
 * every queue's stamp timeline has reached its point. */
struct pvr_g5p_retired {
   struct list_head link;
   struct list_head bos;
   uint32_t count;
   uint64_t points[PVR_MAX_QUEUES];
};

void pvr_g5p_reuse_init(struct pvr_device *device)
{
   const struct pvr_winsys_ops *ops = device->ws->ops;
   struct pvr_g5p_reuse *r;

   device->g5p_reuse = NULL;
   if (!PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g5p) || !pvr_g5p_reuse_option())
      return;
   if (!ops->stamp_create || !ops->stamp_destroy || !ops->stamp_query || !ops->syncs_reset ||
       !vk_sync_type_is_drm_syncobj(&device->pdevice->sync_type))
      return;

   r = vk_zalloc(&device->vk.alloc, sizeof(*r), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!r)
      return; /* reuse is an optimisation: without it, the plain paths */

   simple_mtx_init(&r->mtx, mtx_plain);
   simple_mtx_init(&r->sync_mtx, mtx_plain);
   list_inithead(&r->free_blocks);
   list_inithead(&r->pending);
   r->stats = debug_get_bool_option("PVR_G5P_REUSE_STATS", false);
   device->g5p_reuse = r;
}

void pvr_g5p_reuse_finish(struct pvr_device *device)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;

   if (!r)
      return;

   /* The queues are gone (pvr_arch_queues_destroy()): nothing runs any more. */
   if (r->stats)
      fprintf(stderr,
              "pvr: g5p reuse: blocks reused %" PRIu64 " fresh %" PRIu64 " queries %" PRIu64
              " freed %" PRIu64 " (free %u pending %u); syncs reused %" PRIu64 " fresh %" PRIu64
              " resets %" PRIu64 "\n",
              r->block_reused, r->block_fresh, r->block_queries, r->block_freed, r->free_count,
              r->pending_count, r->sync_reused, r->sync_fresh, r->sync_resets);

   list_for_each_entry_safe (struct pvr_g5p_retired, ret, &r->pending, link) {
      list_for_each_entry_safe (struct pvr_bo, bo, &ret->bos, link) {
         list_del(&bo->link);
         pvr_bo_free(device, bo);
      }
      list_del(&ret->link);
      vk_free(&device->vk.alloc, ret);
   }
   list_for_each_entry_safe (struct pvr_bo, bo, &r->free_blocks, link) {
      list_del(&bo->link);
      pvr_bo_free(device, bo);
   }
   for (uint32_t i = 0; i < r->nclean; i++)
      vk_sync_destroy(&device->vk, r->clean_syncs[i]);
   for (uint32_t i = 0; i < r->ndirty; i++)
      vk_sync_destroy(&device->vk, r->dirty_syncs[i]);

   simple_mtx_destroy(&r->sync_mtx);
   simple_mtx_destroy(&r->mtx);
   vk_free(&device->vk.alloc, r);
   device->g5p_reuse = NULL;
}

VkResult pvr_g5p_queue_stamp_init(struct pvr_device *device, struct pvr_queue *queue, uint32_t index)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;
   VkResult result;

   queue->g5p_index = index;
   queue->g5p_stamp_syncobj = 0;
   queue->g5p_stamp_issued = 0;
   if (!r)
      return VK_SUCCESS;

   assert(index < PVR_MAX_QUEUES);
   /* A queue without a stamp would leave its command buffers' blocks looking
    * unsubmitted: no queue runs without one while reuse is on. */
   result = device->ws->ops->stamp_create(device->ws, &queue->g5p_stamp_syncobj);
   if (result != VK_SUCCESS)
      return result;

   simple_mtx_lock(&r->mtx);
   r->stamp_syncobj[index] = queue->g5p_stamp_syncobj;
   r->completed[index] = 0;
   simple_mtx_unlock(&r->mtx);
   return VK_SUCCESS;
}

void pvr_g5p_queue_stamp_finish(struct pvr_device *device, struct pvr_queue *queue)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;

   if (!r || !queue->g5p_stamp_syncobj)
      return;
   simple_mtx_lock(&r->mtx);
   r->stamp_syncobj[queue->g5p_index] = 0;
   simple_mtx_unlock(&r->mtx);
   device->ws->ops->stamp_destroy(device->ws, queue->g5p_stamp_syncobj);
   queue->g5p_stamp_syncobj = 0;
}

struct pvr_winsys_stamp pvr_g5p_queue_stamp_next(const struct pvr_queue *queue)
{
   if (!queue->g5p_stamp_syncobj)
      return (struct pvr_winsys_stamp){ 0 };
   return (struct pvr_winsys_stamp){
      .syncobj = queue->g5p_stamp_syncobj,
      .point = queue->g5p_stamp_issued + 1,
   };
}

void pvr_g5p_queue_stamp_issued(struct pvr_queue *queue, struct pvr_winsys_stamp stamp)
{
   if (stamp.syncobj) {
      assert(stamp.point == queue->g5p_stamp_issued + 1);
      queue->g5p_stamp_issued = stamp.point;
   }
}

static bool g5p_points_reached(const struct pvr_g5p_reuse *r, const uint64_t points[PVR_MAX_QUEUES])
{
   for (uint32_t q = 0; q < PVR_MAX_QUEUES; q++) {
      if (points[q] > r->completed[q])
         return false;
   }
   return true;
}

/* Free blocks past the cap (the oldest first) onto `out`, to be freed after
 * the lock: pending blocks stay whatever their count. */
static void g5p_trim_locked(struct pvr_g5p_reuse *r, struct list_head *out)
{
   while (r->free_count && r->free_count + r->pending_count > PVR_G5P_REUSE_BLOCK_CAP) {
      struct pvr_bo *bo = list_first_entry(&r->free_blocks, struct pvr_bo, link);

      list_del(&bo->link);
      list_addtail(&bo->link, out);
      r->free_count--;
      r->block_freed++;
   }
}

/* Read every queue's stamp timeline (one ioctl) and free the pending blocks
 * whose points were all reached. */
static void g5p_collect_locked(struct pvr_device *device, struct pvr_g5p_reuse *r)
{
   uint32_t syncobjs[PVR_MAX_QUEUES], index[PVR_MAX_QUEUES];
   uint64_t points[PVR_MAX_QUEUES];
   uint32_t n = 0;

   for (uint32_t q = 0; q < PVR_MAX_QUEUES; q++) {
      if (r->stamp_syncobj[q]) {
         syncobjs[n] = r->stamp_syncobj[q];
         index[n++] = q;
      }
   }
   if (!n || device->ws->ops->stamp_query(device->ws, syncobjs, points, n) != VK_SUCCESS)
      return;
   r->block_queries++;
   for (uint32_t i = 0; i < n; i++)
      r->completed[index[i]] = MAX2(r->completed[index[i]], points[i]);

   list_for_each_entry_safe (struct pvr_g5p_retired, ret, &r->pending, link) {
      if (!g5p_points_reached(r, ret->points))
         continue;
      list_splicetail(&ret->bos, &r->free_blocks);
      r->free_count += ret->count;
      r->pending_count -= ret->count;
      list_del(&ret->link);
      vk_free(&device->vk.alloc, ret);
   }
}

static void g5p_free_blocks(struct pvr_device *device, struct list_head *bos)
{
   list_for_each_entry_safe (struct pvr_bo, bo, bos, link) {
      list_del(&bo->link);
      pvr_bo_free(device, bo);
   }
}

VkResult pvr_g5p_csb_block_alloc(struct pvr_device *device, struct pvr_bo **bo_out)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;
   struct pvr_bo *bo = NULL;
   struct list_head extra;

   *bo_out = NULL;
   if (!r)
      return VK_SUCCESS;

   list_inithead(&extra);
   simple_mtx_lock(&r->mtx);
   /* Ask the kernel (one ioctl) only when there is something to learn: no
    * free block, some pending. A fresh block joins the cache when it is
    * retired, so the cache grows to what the GPU holds in flight. */
   if (list_is_empty(&r->free_blocks) && r->pending_count) {
      g5p_collect_locked(device, r);
      g5p_trim_locked(r, &extra);
   }
   if (!list_is_empty(&r->free_blocks)) {
      bo = list_first_entry(&r->free_blocks, struct pvr_bo, link);
      list_del(&bo->link);
      r->free_count--;
      r->block_reused++;
   } else {
      r->block_fresh++;
   }
   simple_mtx_unlock(&r->mtx);
   g5p_free_blocks(device, &extra);

   if (bo) {
      /* what a new BO holds: the VDM reads ahead of the stream's end */
      memset(bo->bo->map, 0, bo->bo->size);
      *bo_out = bo;
   }
   return VK_SUCCESS;
}

void pvr_g5p_csb_retire(struct pvr_device *device, struct pvr_csb *csb,
                        const uint64_t retire[PVR_MAX_QUEUES])
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;
   struct pvr_g5p_retired *ret = NULL;
   struct list_head extra;
   bool moved = false;
   uint32_t count;

   if (!r || csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED ||
       csb->stream_type == PVR_CMD_STREAM_TYPE_INVALID || list_is_empty(&csb->pvr_bo_list)) {
      pvr_csb_finish(csb);
      return;
   }

   count = list_length(&csb->pvr_bo_list);
   list_inithead(&extra);
   simple_mtx_lock(&r->mtx);
   if (g5p_points_reached(r, retire)) {
      /* never submitted, or already known complete */
      list_splicetail(&csb->pvr_bo_list, &r->free_blocks);
      r->free_count += count;
      moved = true;
   } else {
      ret = vk_alloc(&device->vk.alloc, sizeof(*ret), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (ret) {
         list_inithead(&ret->bos);
         list_splicetail(&csb->pvr_bo_list, &ret->bos);
         ret->count = count;
         memcpy(ret->points, retire, sizeof(ret->points));
         list_addtail(&ret->link, &r->pending);
         r->pending_count += count;
         moved = true;
      }
   }
   g5p_trim_locked(r, &extra);
   simple_mtx_unlock(&r->mtx);
   g5p_free_blocks(device, &extra);

   /* the blocks moved (or, without memory for the record, are freed as
    * before): finish an empty stream */
   if (moved)
      list_inithead(&csb->pvr_bo_list);
   pvr_csb_finish(csb);
}

VkResult pvr_g5p_sync_get(struct pvr_device *device, struct vk_sync **sync_out)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;

   if (r) {
      struct vk_sync *sync = NULL;

      simple_mtx_lock(&r->sync_mtx);
      /* reset in batches: below one, a new sync joins the pool instead */
      if (!r->nclean && r->ndirty >= PVR_G5P_REUSE_SYNC_BATCH &&
          device->ws->ops->syncs_reset(device->ws, r->dirty_syncs, r->ndirty) == VK_SUCCESS) {
         memcpy(r->clean_syncs, r->dirty_syncs, r->ndirty * sizeof(r->dirty_syncs[0]));
         r->nclean = r->ndirty;
         r->ndirty = 0;
         r->sync_resets++;
      }
      if (r->nclean) {
         sync = r->clean_syncs[--r->nclean];
         r->sync_reused++;
      } else {
         r->sync_fresh++;
      }
      simple_mtx_unlock(&r->sync_mtx);
      if (sync) {
         *sync_out = sync;
         return VK_SUCCESS;
      }
   }
   return vk_sync_create(&device->vk, &device->pdevice->sync_type, 0U, 0UL, sync_out);
}

void pvr_g5p_sync_put(struct pvr_device *device, struct vk_sync *sync)
{
   struct pvr_g5p_reuse *r = device->g5p_reuse;

   if (!sync)
      return;
   if (r) {
      assert(sync->type == &device->pdevice->sync_type && !(sync->flags & VK_SYNC_IS_TIMELINE));
      simple_mtx_lock(&r->sync_mtx);
      if (r->ndirty < PVR_G5P_REUSE_SYNC_CAP) {
         r->dirty_syncs[r->ndirty++] = sync;
         sync = NULL;
      }
      simple_mtx_unlock(&r->sync_mtx);
      if (!sync)
         return;
   }
   vk_sync_destroy(&device->vk, sync);
}
