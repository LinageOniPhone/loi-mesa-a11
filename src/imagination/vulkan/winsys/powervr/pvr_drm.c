/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_device_info.h"
#include "pvr_drm.h"
#include "pvr_drm_bo.h"
#include "pvr_drm_job_compute.h"
#include "pvr_drm_job_null.h"
#include "pvr_drm_job_render.h"
#include "pvr_drm_job_transfer.h"
#include "pvr_drm_public.h"
#include "pvr_pass_log.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "util/detect_os.h"
#include "util/log.h"
#include "util/u_atomic.h"
#include "util/os_time.h"
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <unistd.h>

/* Terminal loss diagnostics keep the first failing job's errno. */
void pvr_drm_report_loss(struct pvr_drm_winsys *ws, const char *job_type,
                         const char *source, int status)
{
   if (p_atomic_cmpxchg(&ws->loss_reported, 0, 1) == 0) {
      ws->base.loss_source = source;
      p_atomic_set(&ws->lost, 1);
      const char *message = strerror(status < 0 ? -status : status);
      mesa_loge("%s: device lost: job=%s %s=%d (%s)",
                ws->is_g5p ? "G5P" : "pvr", job_type, source,
                status, message);
   }
}

/* A capable kernel restores a VM before accepting a submit or bind. Reclaim may need time
 * to catch up, but retrying any other error could repeat accepted work.
 */
int pvr_drm_ioctl_retry(struct pvr_drm_winsys *ws, unsigned long request,
                        void *args)
{
   int ret = drmIoctl(ws->base.render_fd, request, args);
   if (!ret || errno != ENOMEM || !(ws->caps & PVR_DRM_CAP_RETRY_ENOMEM))
      return ret;

   const int64_t start = os_time_get_nano();
   const int64_t deadline = start + 2000000000LL;
   unsigned delay_us = 500;
   int err = ENOMEM;
   int64_t now;

   while ((now = os_time_get_nano()) < deadline) {
      os_time_sleep(MIN2(delay_us, (deadline - now + 999) / 1000));
      ret = drmIoctl(ws->base.render_fd, request, args);
      err = ret ? errno : 0;
      if (err != ENOMEM)
         break;
      delay_us = MIN2(delay_us * 2, 50000);
   }

   now = os_time_get_nano();
   if (now - start >= 100000000 || err == ENOMEM) {
      const int64_t last = p_atomic_read(&ws->retry_log_time);
      if (now - last >= 1000000000LL &&
          p_atomic_cmpxchg(&ws->retry_log_time, last, now) == last) {
         mesa_logw("pvr: %s residency retry took %.1f ms (errno %d)",
                   request == DRM_IOCTL_PVR_SUBMIT_JOBS ? "SUBMIT_JOBS" : "VM_MAP",
                   (now - start) / 1000000.0, err);
      }
   }

   errno = err;
   return ret;
}

VkResult pvr_drm_submit_jobs(struct pvr_drm_winsys *ws,
                             struct drm_pvr_ioctl_submit_jobs_args *args,
                             const char *job_type)
{
   /* Every job type submits here, so idle import mappings age out while the
    * process draws, computes or copies.
    */
   pvr_drm_import_cache_expire(ws);

   /* PVR_DEBUG=pass_log: one line per submit ioctl, CLOCK_MONOTONIC before and after (pvr_pass_log.h) */
   if (pvr_pass_log_enabled()) {
      char jobs[17];
      const struct drm_pvr_job *job = (const struct drm_pvr_job *)(uintptr_t)args->jobs.array;
      uint32_t j = 0;
      for (; j < args->jobs.count && j < sizeof(jobs) - 1; j++) {
         const uint32_t type = ((const struct drm_pvr_job *)((const uint8_t *)job + j * args->jobs.stride))->type;
         jobs[j] = type == DRM_PVR_JOB_TYPE_GEOMETRY ? 'g' : type == DRM_PVR_JOB_TYPE_FRAGMENT ? 'f'
                   : type == DRM_PVR_JOB_TYPE_COMPUTE ? 'c' : type == DRM_PVR_JOB_TYPE_TRANSFER_FRAG ? 't' : '?';
      }
      jobs[j] = 0;
      const uint64_t t0 = pvr_pass_log_now_ns();
      const int ret = pvr_drm_ioctl_retry(ws, DRM_IOCTL_PVR_SUBMIT_JOBS, args);
      const int saved = errno;
      pvr_pass_log_submit(job_type, jobs, t0, pvr_pass_log_now_ns(), ret ? -saved : 0);
      errno = saved;
      if (ret == 0)
         return VK_SUCCESS;
   } else if (pvr_drm_ioctl_retry(ws, DRM_IOCTL_PVR_SUBMIT_JOBS, args) == 0)
      return VK_SUCCESS;
   const int err = errno;
   if (err == EIO)
      pvr_drm_report_loss(ws, job_type, "SUBMIT_JOBS errno", err);
   const char *message = strerror(err);
   return vk_errorf(NULL, err == EIO ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "Failed to submit %s job (errno %d: %s)", job_type, err, message);
}

static bool pvr_drm_winsys_is_lost(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   return p_atomic_read(&drm_ws->lost);
}

/* G5P submit reuse: a queue's stamp timeline (pvr_g5p_reuse.h) */
static VkResult pvr_drm_stamp_create(struct pvr_winsys *base, uint32_t *syncobj_out)
{
   if (drmSyncobjCreate(base->render_fd, 0, syncobj_out))
      return vk_errorf(NULL, VK_ERROR_OUT_OF_HOST_MEMORY, "stamp syncobj: %s", strerror(errno));
   return VK_SUCCESS;
}

static void pvr_drm_stamp_destroy(struct pvr_winsys *base, uint32_t syncobj)
{
   drmSyncobjDestroy(base->render_fd, syncobj);
}

static VkResult pvr_drm_stamp_query(struct pvr_winsys *base, const uint32_t *syncobjs,
                                    uint64_t *points, uint32_t count)
{
   /* flags 0: the last point up to which the timeline has signalled */
   if (drmSyncobjQuery(base->render_fd, (uint32_t *)syncobjs, points, count))
      return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "stamp query: %s", strerror(errno));
   return VK_SUCCESS;
}

static VkResult pvr_drm_syncs_reset(struct pvr_winsys *base, struct vk_sync *const *syncs,
                                    uint32_t count)
{
   struct pvr_drm_winsys *ws = to_pvr_drm_winsys(base);
   uint32_t handles[64];
   uint32_t n = 0;

   for (uint32_t i = 0; i < count; i++) {
      struct vk_drm_syncobj *sync = vk_sync_as_drm_syncobj(syncs[i]);
      assert(sync && !(syncs[i]->flags & VK_SYNC_IS_TIMELINE));
      /* the tag names the job a fence error belongs to: a fresh sync has none */
      if (ws->base.job_sync_size && syncs[i]->type->size == ws->base.job_sync_size)
         ((struct pvr_drm_job_sync *)syncs[i])->job_type = NULL;
      handles[n++] = sync->syncobj;
      if (n == ARRAY_SIZE(handles) || i + 1 == count) {
         if (drmSyncobjReset(base->render_fd, handles, n))
            return vk_errorf(NULL, VK_ERROR_OUT_OF_HOST_MEMORY, "syncobj reset: %s", strerror(errno));
         n = 0;
      }
   }
   return VK_SUCCESS;
}

/* A null job's merge syncobj: a reset one kept from an earlier null job if
 * there is one (4 or more dirty ones are reset together first), else a new
 * one.
 * Without G5P reuse: always a new one, as before. */
uint32_t pvr_drm_tmp_syncobj_get(struct pvr_drm_winsys *ws, int *err_out)
{
   uint32_t syncobj = 0;

   *err_out = 0;
   if (ws->g5p_reuse) {
      simple_mtx_lock(&ws->tmp_syncobjs.lock);
      /* reset in batches of 4 or more: below that, a new one joins */
      if (!ws->tmp_syncobjs.nclean && ws->tmp_syncobjs.ndirty >= 4 &&
          !drmSyncobjReset(ws->base.render_fd, ws->tmp_syncobjs.dirty, ws->tmp_syncobjs.ndirty)) {
         memcpy(ws->tmp_syncobjs.clean, ws->tmp_syncobjs.dirty,
                ws->tmp_syncobjs.ndirty * sizeof(uint32_t));
         ws->tmp_syncobjs.nclean = ws->tmp_syncobjs.ndirty;
         ws->tmp_syncobjs.ndirty = 0;
      }
      if (ws->tmp_syncobjs.nclean)
         syncobj = ws->tmp_syncobjs.clean[--ws->tmp_syncobjs.nclean];
      simple_mtx_unlock(&ws->tmp_syncobjs.lock);
      if (syncobj)
         return syncobj;
   }
   if (drmSyncobjCreate(ws->base.render_fd, 0, &syncobj)) {
      *err_out = errno;
      return 0;
   }
   return syncobj;
}

void pvr_drm_tmp_syncobj_put(struct pvr_drm_winsys *ws, uint32_t syncobj)
{
   if (ws->g5p_reuse) {
      simple_mtx_lock(&ws->tmp_syncobjs.lock);
      if (ws->tmp_syncobjs.ndirty < ARRAY_SIZE(ws->tmp_syncobjs.dirty)) {
         ws->tmp_syncobjs.dirty[ws->tmp_syncobjs.ndirty++] = syncobj;
         syncobj = 0;
      }
      simple_mtx_unlock(&ws->tmp_syncobjs.lock);
      if (!syncobj)
         return;
   }
   drmSyncobjDestroy(ws->base.render_fd, syncobj);
}

static VkResult pvr_drm_check_job_fences(struct pvr_winsys *base,
                                          uint32_t count,
                                          const struct vk_sync_wait *waits)
{
   struct pvr_drm_winsys *ws = to_pvr_drm_winsys(base);
   for (uint32_t i = 0; i < count; i++) {
      /* Job out-syncobjs are binary.  A timeline export would not name the
       * specific point that was waited, so leave those to the runtime.
       */
      if ((waits[i].sync->flags & VK_SYNC_IS_TIMELINE) ||
          !ws->base.job_sync_size ||
          waits[i].sync->type->size != ws->base.job_sync_size)
         continue;
      const char *job_type = ((struct pvr_drm_job_sync *)waits[i].sync)->job_type;
      if (!job_type)
         continue;
      struct vk_drm_syncobj *sync = vk_sync_as_drm_syncobj(waits[i].sync);
      int fd = -1;
      if (!sync || drmSyncobjExportSyncFile(ws->base.render_fd, sync->syncobj, &fd))
         continue;
      struct sync_file_info info = { 0 };
      const int ret = ioctl(fd, SYNC_IOC_FILE_INFO, &info);
      close(fd);
      if (!ret && info.status < 0) {
         /* A GPU restart ends every job in flight with -ETIMEDOUT, the hung
          * one and those queued behind it, and ends a fragment job whose
          * geometry job was lost with -ECANCELED (linux pvr_apple.c). Those
          * jobs are gone, the device is not: the client goes on. The bound
          * for a client that hangs the GPU every time is the kernel's: it
          * marks the hung job's context faulty, so that client's next
          * submit fails with EIO and it sees the device lost
          * (pvr_apple_queue.c), one restart rather than a loop of them.
          */
         if (info.status == -ECANCELED) {
            if (p_atomic_inc_return(&ws->jobs_cancelled) == 1)
               mesa_logw("pvr: job=%s not run after a GPU restart: no loss",
                         job_type);
            continue;
         }
         if (info.status == -ETIMEDOUT) {
            p_atomic_inc(&ws->jobs_timed_out);
            mesa_logw("pvr: job=%s ended by a GPU restart: no loss", job_type);
            continue;
         }
         pvr_drm_report_loss(ws, job_type, "fence status", info.status);
         return VK_ERROR_DEVICE_LOST;
      }
   }
   return VK_SUCCESS;
}

static void pvr_drm_finish_heaps(struct pvr_drm_winsys *const drm_ws)
{
   if (!pvr_winsys_helper_winsys_heap_finish(
          &drm_ws->transfer_frag_heap.base)) {
      vk_errorf(NULL,
                VK_ERROR_UNKNOWN,
                "Transfer fragment heap in use, can't deinit");
   }

   if (!pvr_winsys_helper_winsys_heap_finish(&drm_ws->vis_test_heap.base)) {
      vk_errorf(NULL,
                VK_ERROR_UNKNOWN,
                "Visibility test heap in use, can't deinit");
   }

   if (drm_ws->rgn_hdr_heap_present) {
      if (!pvr_winsys_helper_winsys_heap_finish(&drm_ws->rgn_hdr_heap.base)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "Region header heap in use, can't deinit");
      }
   }

   if (!pvr_winsys_helper_winsys_heap_finish(&drm_ws->usc_heap.base))
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "USC heap in use, can't deinit");

   if (!pvr_winsys_helper_winsys_heap_finish(&drm_ws->pds_heap.base))
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "PDS heap in use, can't deinit");

   if (!pvr_winsys_helper_winsys_heap_finish(&drm_ws->general_heap.base))
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "General heap in use, can't deinit");
}

static void pvr_drm_winsys_destroy(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(ws);
   struct drm_pvr_ioctl_destroy_vm_context_args destroy_vm_context_args = {
      .handle = drm_ws->vm_context,
   };

   if (drm_ws->query_only)
      goto out;

   pvr_drm_import_cache_finish(drm_ws);

   pvr_winsys_helper_free_static_memory(drm_ws->general_vma,
                                        drm_ws->pds_vma,
                                        drm_ws->usc_vma);

   pvr_drm_finish_heaps(drm_ws);

   pvr_ioctl(ws->render_fd,
             DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
             &destroy_vm_context_args,
             VK_ERROR_UNKNOWN);

out:
   util_sparse_array_finish(&drm_ws->bo_map);
   u_rwlock_destroy(&drm_ws->dmabuf_bo_lock);

   for (uint32_t i = 0; i < drm_ws->tmp_syncobjs.nclean; i++)
      drmSyncobjDestroy(ws->render_fd, drm_ws->tmp_syncobjs.clean[i]);
   for (uint32_t i = 0; i < drm_ws->tmp_syncobjs.ndirty; i++)
      drmSyncobjDestroy(ws->render_fd, drm_ws->tmp_syncobjs.dirty[i]);
   simple_mtx_destroy(&drm_ws->tmp_syncobjs.lock);
   simple_mtx_destroy(&drm_ws->import_cache.lock);
   vk_free(ws->alloc, drm_ws);
}

/**
 * Linear search a uint32_t array for a value.
 *
 * \param array Pointer to array start.
 * \param len Number of uint32_t terms to compare.
 * \param val The value to search for.
 * \return
 *  * true if val is found, or
 *  * false.
 */
static bool
pvr_u32_in_array(const uint32_t *array, const size_t len, const uint32_t val)
{
   for (int i = 0; i < len; i++) {
      if (array[i] == val)
         return true;
   }

   return false;
}

static VkResult pvr_drm_override_quirks(struct pvr_drm_winsys *drm_ws,
                                        struct pvr_device_info *dev_info)
{
   struct drm_pvr_dev_query_quirks query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_QUIRKS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query,
   };

   /* clang-format off */
#define PVR_QUIRKS(x) \
   x(48545) \
   x(49927) \
   x(51764) \
   x(62269)
   /* clang-format on */

#define PVR_QUIRK_EXPAND_COMMA(number) number,

   const uint32_t supported_quirks[] = { PVR_QUIRKS(PVR_QUIRK_EXPAND_COMMA) };

#undef PVR_QUIRK_EXPAND_COMMA

   VkResult result;

   /* Get the length and allocate enough for it */
   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_DEV_QUERY,
                      &args,
                      VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      goto out;

   /* It's possible there are no quirks, so we can skip the rest. */
   if (!query.count) {
      result = VK_SUCCESS;
      goto out;
   }

   query.quirks = (__u64)vk_zalloc(drm_ws->base.alloc,
                                   sizeof(uint32_t) * query.count,
                                   8,
                                   VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!query.quirks) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   /* Get the data */
   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_DEV_QUERY,
                      &args,
                      VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      goto out_free_quirks;

#define PVR_QUIRK_EXPAND_SET(number)  \
   dev_info->quirks.has_brn##number = \
      pvr_u32_in_array((uint32_t *)query.quirks, query.count, number);

   /*
    * For each quirk, check that if it is a "must have" that it is set in
    * dev_info, then set the dev_info value to the one received from the kernel.
    */
   PVR_QUIRKS(PVR_QUIRK_EXPAND_SET);

#undef PVR_QUIRK_EXPAND_SET
#undef PVR_QUIRKS

   /* Check all musthave quirks are supported */
   for (int i = 0; i < query.musthave_count; i++) {
      if (!pvr_u32_in_array(supported_quirks,
                            ARRAY_SIZE(supported_quirks),
                            ((uint32_t *)query.quirks)[i])) {
         result = VK_ERROR_INCOMPATIBLE_DRIVER;
         goto out_free_quirks;
      }
   }

   result = VK_SUCCESS;

out_free_quirks:
   vk_free(drm_ws->base.alloc, (__u64 *)query.quirks);

out:
   return result;
}

static VkResult pvr_drm_override_enhancements(struct pvr_drm_winsys *drm_ws,
                                              struct pvr_device_info *dev_info)
{
   struct drm_pvr_dev_query_enhancements query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_ENHANCEMENTS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };

   VkResult result;

   /* Get the length and allocate enough for it */
   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_DEV_QUERY,
                      &args,
                      VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      goto out;

   /* It's possible there are no enhancements, so we can skip the rest. */
   if (!query.count) {
      result = VK_SUCCESS;
      goto out;
   }

   query.enhancements = (__u64)vk_zalloc(drm_ws->base.alloc,
                                         sizeof(uint32_t) * query.count,
                                         8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!query.enhancements) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   /* Get the data */
   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_DEV_QUERY,
                      &args,
                      VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      goto out_free_enhancements;

   /* clang-format off */
#define PVR_ENHANCEMENT_SET(number) \
   dev_info->enhancements.has_ern##number = \
      pvr_u32_in_array((uint32_t *)query.enhancements, query.count, number)
   /* clang-format on */

   PVR_ENHANCEMENT_SET(35421);

#undef PVR_ENHANCEMENT_SET

   result = VK_SUCCESS;

out_free_enhancements:
   vk_free(drm_ws->base.alloc, (__u64 *)query.enhancements);

out:
   return result;
}

static VkResult
pvr_drm_get_runtime_info(struct pvr_drm_winsys *drm_ws,
                         struct drm_pvr_dev_query_runtime_info *const value)
{
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET,
      .size = sizeof(*value),
      .pointer = (__u64)value
   };

   return pvr_ioctl(drm_ws->base.render_fd,
                    DRM_IOCTL_PVR_DEV_QUERY,
                    &args,
                    VK_ERROR_INITIALIZATION_FAILED);
}

static VkResult
pvr_drm_get_gpu_info(struct pvr_drm_winsys *drm_ws,
                     struct drm_pvr_dev_query_gpu_info *const value)
{
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_GPU_INFO_GET,
      .size = sizeof(*value),
      .pointer = (__u64)value
   };

   return pvr_ioctl(drm_ws->base.render_fd,
                    DRM_IOCTL_PVR_DEV_QUERY,
                    &args,
                    VK_ERROR_INITIALIZATION_FAILED);
}

static VkResult
pvr_drm_winsys_device_info_init(struct pvr_winsys *ws,
                                struct pvr_device_info *dev_info,
                                struct pvr_device_runtime_info *runtime_info)
{
   struct drm_pvr_dev_query_runtime_info kmd_runtime_info = { 0 };
   struct drm_pvr_dev_query_gpu_info gpu_info = { 0 };
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   VkResult result;
   int ret;

   ret = pvr_device_info_init(dev_info, drm_ws->bvnc);
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_INCOMPATIBLE_DRIVER,
                         "Unsupported BVNC: %u.%u.%u.%u\n",
                         PVR_BVNC_UNPACK_B(drm_ws->bvnc),
                         PVR_BVNC_UNPACK_V(drm_ws->bvnc),
                         PVR_BVNC_UNPACK_N(drm_ws->bvnc),
                         PVR_BVNC_UNPACK_C(drm_ws->bvnc));
      goto err_out;
   }

   result = pvr_drm_override_quirks(drm_ws, dev_info);
   if (result != VK_SUCCESS) {
      mesa_logw("Failed to get quirks for this GPU\n");
      goto err_out;
   }

   result = pvr_drm_override_enhancements(drm_ws, dev_info);
   if (result != VK_SUCCESS) {
      mesa_logw("Failed to get enhancements for this GPU\n");
      goto err_out;
   }

   /* TODO: When kernel support is added, fetch the actual core count. */
   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support))
      pvr_finishme("Core count fetching is unimplemented. Setting 1 for now.");
   runtime_info->core_count = 1;

   result = pvr_drm_get_gpu_info(drm_ws, &gpu_info);
   if (result != VK_SUCCESS)
      goto err_out;

   runtime_info->num_phantoms = gpu_info.num_phantoms;
   /* The A7 (apple-a7.h): 4 clusters, one phantom. Kernels before "drm/imagination: apple: Report the A7's 4
    * clusters" report 6 clusters and 2 phantoms, which upstream's Rogue render path asserts against
    * (pvr_get_simultaneous_num_allocs(); J71 overlay 9). */
   if (PVR_HAS_FEATURE(dev_info, apple_g3)) {
      const uint32_t n = DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U), 4U);
      if (runtime_info->num_phantoms != n)
         mesa_logw("pvr/g3: the kernel reports %" PRIu64 " phantoms; the A7 has %u (4 clusters)",
                   runtime_info->num_phantoms, n);
      runtime_info->num_phantoms = n;
   }

   result = pvr_drm_get_runtime_info(drm_ws, &kmd_runtime_info);
   if (result != VK_SUCCESS)
      goto err_out;

   runtime_info->min_free_list_size = kmd_runtime_info.free_list_min_pages
                                      << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   runtime_info->max_free_list_size = kmd_runtime_info.free_list_max_pages
                                      << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   runtime_info->reserved_shared_size =
      kmd_runtime_info.common_store_alloc_region_size;
   runtime_info->total_reserved_partition_size =
      kmd_runtime_info.common_store_partition_space_size;
   runtime_info->max_coeffs = kmd_runtime_info.max_coeffs;
   runtime_info->cdm_max_local_mem_size_regs =
      kmd_runtime_info.cdm_max_local_mem_size_regs;

   return VK_SUCCESS;

err_out:
   return result;
}

static void pvr_drm_winsys_get_heaps_info(struct pvr_winsys *ws,
                                          struct pvr_winsys_heaps *heaps)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   heaps->general_heap = &drm_ws->general_heap.base;
   heaps->pds_heap = &drm_ws->pds_heap.base;
   heaps->transfer_frag_heap = &drm_ws->transfer_frag_heap.base;
   heaps->usc_heap = &drm_ws->usc_heap.base;
   heaps->vis_test_heap = &drm_ws->vis_test_heap.base;

   if (drm_ws->rgn_hdr_heap_present)
      heaps->rgn_hdr_heap = &drm_ws->rgn_hdr_heap.base;
   else
      heaps->rgn_hdr_heap = &drm_ws->general_heap.base;
}

static const struct pvr_winsys_ops drm_winsys_ops = {
   .destroy = pvr_drm_winsys_destroy,
   .is_lost = pvr_drm_winsys_is_lost,
   .check_job_fences = pvr_drm_check_job_fences,
   .device_info_init = pvr_drm_winsys_device_info_init,
   .get_heaps_info = pvr_drm_winsys_get_heaps_info,
   .buffer_create = pvr_drm_winsys_buffer_create,
   .buffer_create_from_fd = pvr_drm_winsys_buffer_create_from_fd,
   .buffer_destroy = pvr_drm_winsys_buffer_destroy,
   .buffer_set_purgeable = pvr_drm_winsys_buffer_set_purgeable,
   .buffer_get_fd = pvr_drm_winsys_buffer_get_fd,
   .buffer_map = pvr_drm_winsys_buffer_map,
   .buffer_unmap = pvr_drm_winsys_buffer_unmap,
   .heap_alloc = pvr_drm_winsys_heap_alloc,
   .heap_free = pvr_drm_winsys_heap_free,
   .vma_map = pvr_drm_winsys_vma_map,
   .vma_unmap = pvr_drm_winsys_vma_unmap,
   .vma_map_imported = pvr_drm_winsys_vma_map_imported,
   .vma_map_mirror = pvr_drm_winsys_vma_map_mirror,
   .free_list_create = pvr_drm_winsys_free_list_create,
   .free_list_destroy = pvr_drm_winsys_free_list_destroy,
   .render_target_dataset_create = pvr_drm_render_target_dataset_create,
   .render_target_dataset_destroy = pvr_drm_render_target_dataset_destroy,
   .render_ctx_create = pvr_drm_winsys_render_ctx_create,
   .render_ctx_destroy = pvr_drm_winsys_render_ctx_destroy,
   .render_submit = pvr_drm_winsys_render_submit,
   .compute_ctx_create = pvr_drm_winsys_compute_ctx_create,
   .compute_ctx_destroy = pvr_drm_winsys_compute_ctx_destroy,
   .compute_submit = pvr_drm_winsys_compute_submit,
   .transfer_ctx_create = pvr_drm_winsys_transfer_ctx_create,
   .transfer_ctx_destroy = pvr_drm_winsys_transfer_ctx_destroy,
   .transfer_submit = pvr_drm_winsys_transfer_submit,
   .null_job_submit = pvr_drm_winsys_null_job_submit,
   .stamp_create = pvr_drm_stamp_create,
   .stamp_destroy = pvr_drm_stamp_destroy,
   .stamp_query = pvr_drm_stamp_query,
   .syncs_reset = pvr_drm_syncs_reset,
};

struct pvr_static_data_area_description {
   struct pvr_winsys_static_data_offsets offsets;
   size_t total_size;
};

static VkResult pvr_drm_get_heap_static_data_descriptions(
   struct pvr_drm_winsys *const drm_ws,
   struct pvr_static_data_area_description *desc_out,
   const uint32_t pvr_heap_count)
{
   struct drm_pvr_dev_query_static_data_areas query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_STATIC_DATA_AREAS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };
   struct drm_pvr_static_data_area *array;
   VkResult result;

   /* Get the array length */
   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_DEV_QUERY,
                       &args,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "Failed to fetch static area array size");
   if (result != VK_SUCCESS)
      goto out;

   array = vk_alloc(drm_ws->base.alloc,
                    sizeof(*array) * query.static_data_areas.count,
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!array) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   VG(VALGRIND_MAKE_MEM_DEFINED(array,
                                sizeof(*array) *
                                   query.static_data_areas.count));

   query.static_data_areas =
      (struct drm_pvr_obj_array)DRM_PVR_OBJ_ARRAY(query.static_data_areas.count,
                                                  array);

   /* Get the array */
   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_DEV_QUERY,
                       &args,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "Failed to fetch static area offset array");
   if (result != VK_SUCCESS)
      goto out_free_array;

   for (size_t i = 0; i < query.static_data_areas.count; i++) {
      /* Unknown heaps might cause a write outside the array bounds. */
      if (array[i].location_heap_id >= pvr_heap_count)
         continue;

      switch (array[i].area_usage) {
      case DRM_PVR_STATIC_DATA_AREA_EOT:
         desc_out[array[i].location_heap_id].offsets.eot = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_FENCE:
         desc_out[array[i].location_heap_id].offsets.fence = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_VDM_SYNC:
         desc_out[array[i].location_heap_id].offsets.vdm_sync = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_YUV_CSC:
         desc_out[array[i].location_heap_id].offsets.yuv_csc = array[i].offset;
         break;

      default:
         mesa_logd("Unknown drm static area id. ID: %d.", array[i].area_usage);
         continue;
      }

      desc_out[array[i].location_heap_id].total_size += array[i].size;
   }

   result = VK_SUCCESS;

out_free_array:
   vk_free(drm_ws->base.alloc, array);

out:
   return result;
}

static VkResult pvr_drm_setup_heaps(struct pvr_drm_winsys *const drm_ws)
{
   struct pvr_winsys_heap *const winsys_heaps[] = {
      [DRM_PVR_HEAP_GENERAL] = &drm_ws->general_heap.base,
      [DRM_PVR_HEAP_PDS_CODE_DATA] = &drm_ws->pds_heap.base,
      [DRM_PVR_HEAP_USC_CODE] = &drm_ws->usc_heap.base,
      [DRM_PVR_HEAP_RGNHDR] = &drm_ws->rgn_hdr_heap.base,
      [DRM_PVR_HEAP_VIS_TEST] = &drm_ws->vis_test_heap.base,
      [DRM_PVR_HEAP_TRANSFER_FRAG] = &drm_ws->transfer_frag_heap.base,
   };

/* PVR_HEAP_COUNT_MAX_SUPPORTED tracks the largest range that includes all
 * heap indices supported by this Vulkan driver.
 *
 * PVR_HEAP_COUNT_MIN_REQUIRED tracks the largest range that includes only
 * heap indices strictly required by this Vulkan driver.
 *
 * PVR_HEAP_COUNT_MAX_SUPPORTED and PVR_HEAP_COUNT_MIN_REQUIRED depend on
 * UM only and shouldn't be confused with optional heaps.
 * DRM_IOCTL_PVR_DEV_QUERY with DRM_PVR_DEV_QUERY_GPU_INFO_GET will always
 * return indices for optional heaps if they lie within a range requested
 * by UM with query.heaps.count.
 */
#define PVR_HEAP_COUNT_MAX_SUPPORTED (ARRAY_SIZE(winsys_heaps))
#define PVR_HEAP_COUNT_MIN_REQUIRED (DRM_PVR_HEAP_TRANSFER_FRAG + 1)

   struct pvr_static_data_area_description
      static_data_descriptions[PVR_HEAP_COUNT_MAX_SUPPORTED] = { 0 };
   struct drm_pvr_heap array[PVR_HEAP_COUNT_MAX_SUPPORTED] = { 0 };
   struct drm_pvr_dev_query_heap_info query = {
      .heaps = DRM_PVR_OBJ_ARRAY(ARRAY_SIZE(array), array),
   };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };
   VkResult result;
   int i = 0;

   static_assert(PVR_HEAP_COUNT_MAX_SUPPORTED <= DRM_PVR_HEAP_COUNT &&
                 PVR_HEAP_COUNT_MAX_SUPPORTED >= PVR_HEAP_COUNT_MIN_REQUIRED,
                 "Max supported heap count not in the expected range");
   static_assert(ARRAY_SIZE(array) == ARRAY_SIZE(static_data_descriptions),
                 "DRM heap array length must match static area array");
   static_assert(ARRAY_SIZE(array) == ARRAY_SIZE(winsys_heaps),
                 "DRM heap array length must match winsys heap array");

   /* Copy all heaps from the kernel into the array */
   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_DEV_QUERY,
                       &args,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "Failed to fetch heap info array");
   if (result != VK_SUCCESS)
      return result;

   if (query.heaps.count < PVR_HEAP_COUNT_MIN_REQUIRED) {
      mesa_loge("Unsupported number of PVR DRM heaps");
      return VK_ERROR_INITIALIZATION_FAILED;
   }
#undef PVR_HEAP_COUNT_MIN_REQUIRED

   /* The kernel should never return more heaps than requested. */
   if (query.heaps.count > PVR_HEAP_COUNT_MAX_SUPPORTED) {
      mesa_logw("Unexpected number of PVR DRM heaps");
      query.heaps.count = PVR_HEAP_COUNT_MAX_SUPPORTED;
   }
#undef PVR_HEAP_COUNT_MAX_SUPPORTED

   result = pvr_drm_get_heap_static_data_descriptions(drm_ws,
                                                      static_data_descriptions,
                                                      ARRAY_SIZE(static_data_descriptions));
   if (result != VK_SUCCESS)
      return result;

   for (; i < query.heaps.count; i++) {
      const bool present = array[i].size;
      const pvr_dev_addr_t base_addr = PVR_DEV_ADDR(array[i].base);
      const pvr_dev_addr_t vma_heap_begin_addr =
         PVR_DEV_ADDR_OFFSET(base_addr, static_data_descriptions[i].total_size);
      const uint64_t vma_heap_size =
         array[i].size - static_data_descriptions[i].total_size;

      /* Optional heaps */
      switch (i) {
      case DRM_PVR_HEAP_RGNHDR:
         drm_ws->rgn_hdr_heap_present = present;
         if (!present)
            continue;
         break;
      default:
         break;
      }

      /* Required heaps */
      if (!present) {
         result = vk_errorf(NULL,
                            VK_ERROR_INITIALIZATION_FAILED,
                            "Required heap not present: %d.",
                            i);
         goto err_pvr_drm_heap_finish_all_heaps;
      }

      assert(base_addr.addr);
      assert(static_data_descriptions[i].total_size <= array[i].size);

      winsys_heaps[i]->ws = &drm_ws->base;
      winsys_heaps[i]->base_addr = base_addr;
      winsys_heaps[i]->static_data_carveout_addr = base_addr;
      winsys_heaps[i]->size = array[i].size;
      winsys_heaps[i]->static_data_carveout_size =
         static_data_descriptions[i].total_size;
      winsys_heaps[i]->page_size = 1 << array[i].page_size_log2;
      winsys_heaps[i]->log2_page_size = array[i].page_size_log2;

      /* For now we don't support the heap page size being different from the
       * host page size.
       */
      assert(winsys_heaps[i]->page_size == drm_ws->base.page_size);
      assert(winsys_heaps[i]->log2_page_size == drm_ws->base.log2_page_size);

      winsys_heaps[i]->static_data_offsets =
         static_data_descriptions[i].offsets;

      util_vma_heap_init(&winsys_heaps[i]->vma_heap,
                         vma_heap_begin_addr.addr,
                         vma_heap_size);

      winsys_heaps[i]->vma_heap.alloc_high = false;

      /* It's expected that the heap destroy function to be the last thing that
       * is called, so we start the ref_count at 0.
       */
      p_atomic_set(&winsys_heaps[i]->ref_count, 0);

      if (pthread_mutex_init(&winsys_heaps[i]->lock, NULL)) {
         result = vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
         goto err_pvr_drm_heap_finish_all_heaps;
      }
   }

   return VK_SUCCESS;

err_pvr_drm_heap_finish_all_heaps:
   /* Undo from where we left off */
   while (--i >= 0) {
      /* Optional heaps */
      switch (i) {
      case DRM_PVR_HEAP_RGNHDR:
         if (drm_ws->rgn_hdr_heap_present)
            break;
         continue;
      default:
         break;
      }

      pvr_winsys_helper_winsys_heap_finish(winsys_heaps[i]);
   }

   return result;
}

VkResult pvr_drm_winsys_create(const int render_fd,
                               const int display_fd,
                               const bool query_only,
                               const VkAllocationCallbacks *alloc,
                               struct pvr_winsys **const ws_out)
{
   struct drm_pvr_ioctl_create_vm_context_args create_vm_context_args = { 0 };
   struct drm_pvr_ioctl_destroy_vm_context_args destroy_vm_context_args = { 0 };
   struct drm_pvr_dev_query_gpu_info gpu_info = { 0 };

   struct pvr_drm_winsys *drm_ws;
   VkResult result;
   int err;

   drm_ws =
      vk_zalloc(alloc, sizeof(*drm_ws), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_ws) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   drm_ws->base.ops = &drm_winsys_ops;
   drm_ws->base.render_fd = render_fd;
   drm_ws->base.display_fd = display_fd;
   drm_ws->base.alloc = alloc;

   struct drm_pvr_dev_query_caps caps = { 0 };
   struct drm_pvr_ioctl_dev_query_args caps_query = {
      .type = DRM_PVR_DEV_QUERY_CAPS_GET,
      .size = sizeof(caps),
      .pointer = (uintptr_t)&caps,
   };
   if (!drmIoctl(render_fd, DRM_IOCTL_PVR_DEV_QUERY, &caps_query))
      drm_ws->caps = caps.caps;
   /* An unknown query on an older kernel leaves capabilities disabled. */

   os_get_page_size(&drm_ws->base.page_size);
   drm_ws->base.log2_page_size = util_logbase2(drm_ws->base.page_size);

   drm_ws->base.syncobj_type = vk_drm_syncobj_get_type(render_fd);
   drm_ws->base.sync_types[0] = &drm_ws->base.syncobj_type;
   drm_ws->base.sync_types[1] = NULL;

   err = u_rwlock_init(&drm_ws->dmabuf_bo_lock);
   if (err) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_vk_free_drm_ws;
   }

   util_sparse_array_init(&drm_ws->bo_map,
                          sizeof(struct pvr_drm_winsys_bo),
                          512);
   simple_mtx_init(&drm_ws->tmp_syncobjs.lock, mtx_plain);
   /* Off on Android: every process that samples a window buffer (system_server,
    * SystemUI, SurfaceFlinger...) would keep up to the LRU's 64 MiB of buffers
    * the app has freed, and gralloc's are scarce (CMA, on the A10).
    */
   drm_ws->import_cache.enabled =
      debug_get_bool_option("PVR_IMPORT_CACHE", !DETECT_OS_ANDROID);
   /* 2 s: a 32-surface video decode pool at 24 fps comes back to each
    * surface every 1.33 s and must stay cached.
    */
   const int64_t idle_ms = debug_get_num_option("PVR_IMPORT_CACHE_IDLE_MS", 2000);
   drm_ws->import_cache.idle_ns = CLAMP(idle_ms, 0, INT64_MAX / 1000000) * 1000000;
   simple_mtx_init(&drm_ws->import_cache.lock, mtx_plain);
   list_inithead(&drm_ws->import_cache.lru);

   result = pvr_drm_get_gpu_info(drm_ws, &gpu_info);
   if (result != VK_SUCCESS)
      goto err_util_sparse_array_finish_bo_map;

   drm_ws->bvnc = gpu_info.gpu_id;

   struct pvr_device_info info;
   if (!pvr_device_info_init(&info, drm_ws->bvnc)) {
      drm_ws->is_g5p = PVR_HAS_FEATURE(&info, apple_g5p);
      drm_ws->job_fence_errors = drm_ws->is_g5p ||
                                 PVR_HAS_FEATURE(&info, apple_g9p);
      drm_ws->base.job_sync_size = drm_ws->job_fence_errors
                                    ? sizeof(struct pvr_drm_job_sync) : 0;
      drm_ws->g5p_reuse = drm_ws->is_g5p && pvr_g5p_reuse_option();
      /* The physical-device winsys on A8 through A10 only answers device
       * queries. The VkDevice's winsys owns the VM, heaps and static memory.
       */
      drm_ws->query_only = query_only && (drm_ws->is_g5p ||
                                          PVR_HAS_FEATURE(&info, apple_g9p));
   }
   if (drm_ws->query_only) {
      *ws_out = &drm_ws->base;
      return VK_SUCCESS;
   }

   result = pvr_ioctl(render_fd,
                      DRM_IOCTL_PVR_CREATE_VM_CONTEXT,
                      &create_vm_context_args,
                      VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      goto err_pvr_destroy_vm_context;

   drm_ws->vm_context = create_vm_context_args.handle;

   result = pvr_drm_setup_heaps(drm_ws);
   if (result != VK_SUCCESS)
      goto err_pvr_destroy_vm_context;

   result =
      pvr_winsys_helper_allocate_static_memory(&drm_ws->base,
                                               pvr_drm_heap_alloc_carveout,
                                               &drm_ws->general_heap.base,
                                               &drm_ws->pds_heap.base,
                                               &drm_ws->usc_heap.base,
                                               &drm_ws->general_vma,
                                               &drm_ws->pds_vma,
                                               &drm_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_pvr_heap_finish;

   result = pvr_winsys_helper_fill_static_memory(&drm_ws->base,
                                                 drm_ws->general_vma,
                                                 drm_ws->pds_vma,
                                                 drm_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_pvr_free_static_memory;

   *ws_out = &drm_ws->base;

   return VK_SUCCESS;

err_pvr_free_static_memory:
   pvr_winsys_helper_free_static_memory(drm_ws->general_vma,
                                        drm_ws->pds_vma,
                                        drm_ws->usc_vma);

err_pvr_heap_finish:
   pvr_drm_finish_heaps(drm_ws);

err_pvr_destroy_vm_context:
   destroy_vm_context_args.handle = drm_ws->vm_context;
   pvr_ioctl(render_fd,
             DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
             &destroy_vm_context_args,
             VK_ERROR_UNKNOWN);

err_util_sparse_array_finish_bo_map:
   simple_mtx_destroy(&drm_ws->import_cache.lock);
   simple_mtx_destroy(&drm_ws->tmp_syncobjs.lock);
   util_sparse_array_finish(&drm_ws->bo_map);
   u_rwlock_destroy(&drm_ws->dmabuf_bo_lock);

err_vk_free_drm_ws:
   vk_free(alloc, drm_ws);

err_out:
   return result;
}
