/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#include "xd_device.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "drm-uapi/pvr_drm.h"
#include "util/macros.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_math.h"

/* a buffer freed while a queued job still used it: freed once point is reached */
struct xd_zombie {
   struct xd_bo *bo;
   uint64_t point;
};

static void xd_bo_free(struct xd_device *dev, struct xd_bo *bo);
static void xd_bo_release(struct xd_device *dev, struct xd_bo *bo);

struct xd_env xd_env;

void
xd_env_init(void)
{
   xd_env.debug = getenv("XD_DEBUG");
   xd_env.dump_passes = getenv("XD_DUMP_PASSES");
   xd_env.dump_zs = getenv("XD_DUMP_ZS");
   xd_env.depth_pad = getenv("XD_DEPTH_PAD");
   xd_env.init = true;
}

/*
 * The buffer cache: buffers whose jobs have run wait in it for another
 * buffer of their bucket and heap, at most XD_BO_CACHE_MAX bytes and
 * XD_BO_CACHE_AGE; buffers of up to XD_BO_CACHE_MAX_BO bytes. Bucket sizes:
 * whole pages up to four pages, then four steps per power of two (at most
 * a quarter wasted), so that a pass's stream of a few more or fewer draws
 * finds the last one's.
 */
#define XD_BO_CACHE_MAX    (96ull << 20)
#define XD_BO_CACHE_MAX_BO (32ull << 20)
#define XD_BO_CACHE_AGE    (2000ll * 1000 * 1000) /* ns */

struct xd_bo_cached {
   struct xd_bo *bo;
   int64_t freed;   /* os_time_get_nano() */
};

static uint64_t
xd_bo_bucket(uint64_t size)
{
   size = align64(MAX2(size, 1), XD_PAGE);
   if (size <= 4 * XD_PAGE)
      return size;
   const unsigned l = util_logbase2_64(size - 1);   /* 2^l < size <= 2^(l + 1) */
   return align64(size, MAX2(1ull << (l - 2), XD_PAGE));
}

/* an idle cached buffer of exactly this size and heap, or NULL */
static struct xd_bo *
xd_bo_cache_take(struct xd_device *dev, uint64_t size, enum xd_heap heap)
{
   struct xd_bo *bo = NULL;

   simple_mtx_lock(&dev->lock);
   struct xd_bo_cached *c = dev->bo_cache.data;
   const unsigned n = util_dynarray_num_elements(&dev->bo_cache, struct xd_bo_cached);
   for (unsigned i = n; i-- > 0;) {   /* the most recently freed first */
      if (c[i].bo->size == size && c[i].bo->heap == heap) {
         bo = c[i].bo;
         memmove(&c[i], &c[i + 1], (n - i - 1) * sizeof(*c));
         util_dynarray_resize(&dev->bo_cache, struct xd_bo_cached, n - 1);
         dev->bo_cache_bytes -= size;
         break;
      }
   }
   simple_mtx_unlock(&dev->lock);
   if (bo)
      bo->busy = 0;
   return bo;
}

/* a cacheable buffer whose jobs have run into the cache; the oldest ones
 * out past the cache's limits */
static void
xd_bo_cache_put(struct xd_device *dev, struct xd_bo *bo)
{
   const int64_t now = os_time_get_nano();
   struct xd_bo *evict[16];
   unsigned nevict = 0;

   simple_mtx_lock(&dev->lock);
   struct xd_bo_cached e = { bo, now };
   util_dynarray_append(&dev->bo_cache, struct xd_bo_cached, e);
   dev->bo_cache_bytes += bo->size;
   struct xd_bo_cached *c = dev->bo_cache.data;
   unsigned n = util_dynarray_num_elements(&dev->bo_cache, struct xd_bo_cached), k = 0;
   while (k < n - 1 && nevict < ARRAY_SIZE(evict) &&
          (dev->bo_cache_bytes > XD_BO_CACHE_MAX || now - c[k].freed > XD_BO_CACHE_AGE)) {
      evict[nevict++] = c[k].bo;
      dev->bo_cache_bytes -= c[k].bo->size;
      k++;
   }
   if (k) {
      memmove(c, c + k, (n - k) * sizeof(*c));
      util_dynarray_resize(&dev->bo_cache, struct xd_bo_cached, n - k);
   }
   simple_mtx_unlock(&dev->lock);
   for (unsigned i = 0; i < nevict; ++i)
      xd_bo_release(dev, evict[i]);
}

static int
xd_ioctl(struct xd_device *dev, unsigned long req, void *arg)
{
   int ret;

   do {
      ret = ioctl(dev->fd, req, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : 0;
}

/*
 * The heaps from DEV_QUERY: general (0), PDS code/data (1, the A11's state
 * data heap at XD_STATE_BASE), USC code (2).
 */
static bool
xd_query_heaps(struct xd_device *dev)
{
   struct drm_pvr_heap heaps[8] = {0};
   struct drm_pvr_dev_query_heap_info info = {
      .heaps = {
         .stride = sizeof(heaps[0]),
         .count = ARRAY_SIZE(heaps),
         .array = (uintptr_t)heaps,
      },
   };
   struct drm_pvr_ioctl_dev_query_args q = {
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .pointer = (uintptr_t)&info,
      .size = sizeof(info),
   };

   if (xd_ioctl(dev, DRM_IOCTL_PVR_DEV_QUERY, &q) || info.heaps.count < 3)
      return false;
   dev->heap_base[XD_HEAP_GENERAL] = heaps[DRM_PVR_HEAP_GENERAL].base;
   dev->heap_size[XD_HEAP_GENERAL] = heaps[DRM_PVR_HEAP_GENERAL].size;
   dev->heap_base[XD_HEAP_STATE] = heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base;
   dev->heap_size[XD_HEAP_STATE] = heaps[DRM_PVR_HEAP_PDS_CODE_DATA].size;
   dev->heap_base[XD_HEAP_USC] = heaps[DRM_PVR_HEAP_USC_CODE].base;
   dev->heap_size[XD_HEAP_USC] = heaps[DRM_PVR_HEAP_USC_CODE].size;
   /* the A11's layout (x-droid kernel patch 0033): anything else is not ours */
   if (dev->heap_base[XD_HEAP_STATE] != XD_STATE_BASE ||
       dev->heap_base[XD_HEAP_USC] < XD_USC_BASE ||
       dev->heap_base[XD_HEAP_USC] + dev->heap_size[XD_HEAP_USC] > XD_USC_BASE + (1ull << 32))
      return false;
   return true;
}

bool
xd_device_init(struct xd_device *dev, int fd)
{
   struct drm_pvr_ioctl_create_vm_context_args vm = {0};

   memset(dev, 0, sizeof(*dev));
   xd_env_init();
   dev->fd = fd;
   if (!xd_query_heaps(dev)) {
      mesa_loge("xdroid: not an A11 with x-droid's kernel interface");
      return false;
   }
   if (xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_VM_CONTEXT, &vm)) {
      mesa_loge("xdroid: CREATE_VM_CONTEXT failed");
      return false;
   }
   dev->vm = vm.handle;
   /* occlusion queries: the driver's patch level 1 says render commands
    * take a result buffer (x-droid kernel patch 0056). Without one the
    * visibility test must stay off: its counts would go to address 0 */
   struct drm_version ver = {0};
   dev->occlusion = !ioctl(fd, DRM_IOCTL_VERSION, &ver) && ver.version_major == 1 &&
                    (ver.version_minor > 0 || ver.version_patchlevel >= 1);
   /* patch level 2: render commands take the client's background and
    * end-of-tile programs and a separate stencil plane (patch 0057);
    * XD_DEBUG=noclient keeps the kernel's programs (one target) */
   dev->client_programs = dev->occlusion &&
                          (ver.version_minor > 0 || ver.version_patchlevel >= 2) &&
                          !xd_debug("noclient");
   dev->fresh_va = xd_debug("fresh-va");
   simple_mtx_init(&dev->lock, mtx_plain);
   simple_mtx_init(&dev->sync_lock, mtx_plain);
   util_dynarray_init(&dev->zombies, NULL);
   util_dynarray_init(&dev->bo_cache, NULL);
   for (unsigned h = 0; h < XD_HEAP_COUNT; ++h)
      util_vma_heap_init(&dev->heap[h], dev->heap_base[h], dev->heap_size[h]);

   /* queued renders: a render context and the timeline its jobs signal */
   if (!xd_debug("sync")) {
      struct drm_pvr_ioctl_create_context_args c = {
         .type = DRM_PVR_CTX_TYPE_RENDER,
         .priority = DRM_PVR_CTX_PRIORITY_NORMAL,
         .vm_context_handle = dev->vm,
      };
      struct drm_syncobj_create sc = {0};

      if (!xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_CONTEXT, &c)) {
         if (!xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_CREATE, &sc)) {
            dev->rctx = c.handle;
            dev->timeline = sc.handle;
         } else {
            struct drm_pvr_ioctl_destroy_context_args d = { .handle = c.handle };
            xd_ioctl(dev, DRM_IOCTL_PVR_DESTROY_CONTEXT, &d);
         }
      }
   }
   return true;
}

/* the timeline's point reached (0 if it cannot be read) */
static uint64_t
xd_query_point(struct xd_device *dev)
{
   uint64_t v = 0;
   struct drm_syncobj_timeline_array a = {
      .handles = (uintptr_t)&dev->timeline,
      .points = (uintptr_t)&v,
      .count_handles = 1,
   };

   return xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_QUERY, &a) ? 0 : v;
}

/* free the buffers whose jobs have run; caller holds sync_lock */
static void
xd_reap(struct xd_device *dev)
{
   unsigned n = 0;
   struct xd_zombie *z = dev->zombies.data;

   for (unsigned i = 0; i < util_dynarray_num_elements(&dev->zombies, struct xd_zombie); ++i) {
      if (z[i].point <= dev->done)
         xd_bo_free(dev, z[i].bo);
      else
         z[n++] = z[i];
   }
   util_dynarray_resize(&dev->zombies, struct xd_zombie, n);
}

int
xd_export_point(struct xd_device *dev, uint64_t point)
{
   struct drm_syncobj_create c = {0};

   if (!point || !dev->rctx)
      return -1;
   simple_mtx_lock(&dev->sync_lock);
   const bool reached = point <= dev->done;
   simple_mtx_unlock(&dev->sync_lock);
   if (reached)
      return -1;
   /* the timeline point's fence into a binary syncobj, exported from there */
   if (!xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_CREATE, &c)) {
      struct drm_syncobj_transfer t = {
         .src_handle = dev->timeline, .dst_handle = c.handle, .src_point = point,
         .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
      };
      struct drm_syncobj_handle h = {
         .handle = c.handle, .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE, .fd = -1,
      };
      struct drm_syncobj_destroy d = { .handle = c.handle };
      int err = xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_TRANSFER, &t);

      if (!err)
         err = xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h);
      xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
      if (!err && h.fd >= 0)
         return h.fd;
   }
   xd_wait_point(dev, point, -1);
   return -1;
}

uint64_t
xd_last_point(struct xd_device *dev)
{
   simple_mtx_lock(&dev->sync_lock);
   uint64_t p = dev->submitted;
   simple_mtx_unlock(&dev->sync_lock);
   return p;
}

bool
xd_wait_point(struct xd_device *dev, uint64_t point, int64_t timeout_ns)
{
   if (!point || !dev->rctx)
      return true;
   simple_mtx_lock(&dev->sync_lock);
   const bool reached = point <= dev->done;
   simple_mtx_unlock(&dev->sync_lock);
   if (reached)
      return true;

   struct drm_syncobj_timeline_wait w = {
      .handles = (uintptr_t)&dev->timeline,
      .points = (uintptr_t)&point,
      .timeout_nsec = timeout_ns < 0 ? INT64_MAX : (int64_t)os_time_get_absolute_timeout(timeout_ns),
      .count_handles = 1,
      .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
   };
   if (xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &w))
      return false;
   simple_mtx_lock(&dev->sync_lock);
   dev->done = MAX2(dev->done, point);
   xd_reap(dev);
   simple_mtx_unlock(&dev->sync_lock);
   return true;
}

void
xd_device_fini(struct xd_device *dev)
{
   struct drm_pvr_ioctl_destroy_vm_context_args vm = { .handle = dev->vm };

   if (dev->rctx) {
      struct drm_pvr_ioctl_destroy_context_args c = { .handle = dev->rctx };
      struct drm_syncobj_destroy t = { .handle = dev->timeline };

      xd_wait_point(dev, xd_last_point(dev), -1);
      simple_mtx_lock(&dev->sync_lock);
      dev->done = dev->submitted;
      xd_reap(dev);
      simple_mtx_unlock(&dev->sync_lock);
      xd_ioctl(dev, DRM_IOCTL_PVR_DESTROY_CONTEXT, &c);
      xd_ioctl(dev, DRM_IOCTL_SYNCOBJ_DESTROY, &t);
   }
   util_dynarray_fini(&dev->zombies);
   util_dynarray_foreach(&dev->bo_cache, struct xd_bo_cached, c)
      xd_bo_release(dev, c->bo);
   util_dynarray_fini(&dev->bo_cache);
   simple_mtx_destroy(&dev->sync_lock);
   xd_ioctl(dev, DRM_IOCTL_PVR_DESTROY_VM_CONTEXT, &vm);
   for (unsigned h = 0; h < XD_HEAP_COUNT; ++h)
      util_vma_heap_finish(&dev->heap[h]);
   simple_mtx_destroy(&dev->lock);
}

struct xd_bo *
xd_bo_create(struct xd_device *dev, uint64_t size, enum xd_heap heap)
{
   const uint64_t bsize = xd_bo_bucket(size);
   const bool cacheable = bsize <= XD_BO_CACHE_MAX_BO && !dev->fresh_va;
   struct xd_bo *bo = cacheable ? xd_bo_cache_take(dev, bsize, heap) : NULL;

   if (bo)
      return bo;
   bo = calloc(1, sizeof(*bo));
   struct drm_pvr_ioctl_create_bo_args c = {
      .size = bsize,
      .flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
   };
   struct drm_pvr_ioctl_get_bo_mmap_offset_args mo = {0};
   struct drm_pvr_ioctl_vm_map_args m = {0};

   if (!bo)
      return NULL;
   bo->cacheable = cacheable;
   bo->heap = heap;
   bo->size = c.size;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_BO, &c))
      goto fail_free;
   bo->handle = c.handle;
   mo.handle = bo->handle;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &mo))
      goto fail_close;
   bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, mo.offset);
   if (bo->map == MAP_FAILED)
      goto fail_close;

   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[heap], bo->size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   if (!bo->va)
      goto fail_unmap;
   m.vm_context_handle = dev->vm;
   m.device_addr = bo->va;
   m.handle = bo->handle;
   m.size = bo->size;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m))
      goto fail_va;
   return bo;

fail_va:
   simple_mtx_lock(&dev->lock);
   util_vma_heap_free(&dev->heap[heap], bo->va, bo->size);
   simple_mtx_unlock(&dev->lock);
fail_unmap:
   munmap(bo->map, bo->size);
fail_close: {
   struct drm_gem_close cl = { .handle = bo->handle };
   xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
}
fail_free:
   free(bo);
   return NULL;
}

struct xd_bo *
xd_bo_import(struct xd_device *dev, int fd, uint64_t size, enum xd_heap heap)
{
   struct xd_bo *bo = calloc(1, sizeof(*bo));
   struct drm_prime_handle ph = { .fd = fd };
   struct drm_pvr_ioctl_vm_map_args m = {0};

   if (!bo)
      return NULL;
   if (xd_ioctl(dev, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph)) {
      free(bo);
      return NULL;
   }
   bo->handle = ph.handle;
   bo->heap = heap;
   bo->size = align64(size, XD_PAGE);
   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[heap], bo->size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   m.vm_context_handle = dev->vm;
   m.device_addr = bo->va;
   m.handle = bo->handle;
   m.size = bo->size;
   if (!bo->va || xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m)) {
      struct drm_gem_close cl = { .handle = bo->handle };

      if (bo->va) {
         simple_mtx_lock(&dev->lock);
         util_vma_heap_free(&dev->heap[heap], bo->va, bo->size);
         simple_mtx_unlock(&dev->lock);
      }
      xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
      free(bo);
      return NULL;
   }
   /* A CPU mapping as well, through the dma-buf (the exporter's own): the
    * blits, copies and readbacks that read a window's buffer (Skia's
    * save-behind copies what it will draw behind, glReadPixels) map it.
    * Without one they did nothing. */
   bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (bo->map == MAP_FAILED)
      bo->map = mmap(NULL, bo->size, PROT_READ, MAP_SHARED, fd, 0);
   if (bo->map == MAP_FAILED)
      bo->map = NULL;
   return bo;
}

/* the page (at its offset in the depth span) that holds pixel x, y of a w
 * by h depth plane: 4 tiles of 4 KiB per 16 KiB page, 8 at 2 KiB */
uint64_t
xd_zs_depth_page(unsigned x, unsigned y, unsigned w, unsigned h, bool depth16)
{
   return (xd_zs_tile(x / 32, y / 32, (w + 31) / 32, (h + 31) / 32) >> (depth16 ? 3 : 2)) *
          XD_PAGE;
}

/*
 * The render job stores depth as 32x32 tiles of 4 KiB in the texture
 * twiddle's order (xd_zs_tile), the stencil plane likewise at 1 KiB per
 * tile (x-droid kernel patches 0036, 0037, 0044), 16-bit depth at 2 KiB
 * (patch 0038): a 16 KiB GPU page holds 4 depth tiles (8 at 16 bits, 16
 * stencil tiles). iOS maps only the pages its image touches (its
 * Depth32Float textures hold whole page groups row by row, 0xaf8000 bytes
 * at 1125x2436, inside the span of the tile order): so does this, the
 * pages a tile lands in, each mapped at its place in a reserved span; the
 * rest of the span stays unmapped.
 */
struct xd_bo *
xd_bo_create_zs(struct xd_device *dev, unsigned w, unsigned h, bool stencil, bool depth16)
{
   const unsigned tx = (w + 31) / 32, ty = (h + 31) / 32;
   const uint64_t last = xd_zs_tile(tx - 1, ty - 1, tx, ty);
   const unsigned dpages = (unsigned)(last >> (depth16 ? 3 : 2)) + 1;
   const unsigned spages = stencil ? (unsigned)(last >> 4) + 1 : 0;
   const uint64_t dspan = (uint64_t)dpages * XD_PAGE, sspan = (uint64_t)spages * XD_PAGE;
   /* the pages some tile lands in: depth first, then stencil */
   uint8_t *used = calloc(dpages + spages, 1);
   unsigned n = 0;
   for (unsigned y = 0; used && y < ty; ++y)
      for (unsigned x = 0; x < tx; ++x) {
         const uint64_t t = xd_zs_tile(x, y, tx, ty);
         used[t >> (depth16 ? 3 : 2)] = 1;
         if (stencil)
            used[dpages + (t >> 4)] = 1;
      }
   for (unsigned i = 0; used && i < dpages + spages; ++i)
      n += used[i];
   struct xd_bo *bo = used ? calloc(1, sizeof(*bo)) : NULL;
   struct drm_pvr_ioctl_create_bo_args c = {
      .size = (uint64_t)n * XD_PAGE,
      .flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
   };
   struct drm_pvr_ioctl_get_bo_mmap_offset_args mo = {0};

   assert(dspan == (((depth16 ? XD_DEPTH16_SIZE(w, h) : XD_DEPTH_SIZE(w, h)) + XD_PAGE - 1) &
                    ~(uint64_t)(XD_PAGE - 1)));
   if (!bo) {
      free(used);
      return NULL;
   }
   bo->heap = XD_HEAP_GENERAL;
   bo->size = c.size;
   bo->va_size = dspan + sspan;
   bo->pages = calloc(n, sizeof(uint64_t));
   bo->nspan = dpages + spages;
   bo->span = calloc(bo->nspan, sizeof(uint32_t));
   if (!bo->pages || !bo->span || xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_BO, &c)) {
      free(bo->pages);
      free(bo->span);
      free(bo);
      free(used);
      return NULL;
   }
   bo->handle = c.handle;
   mo.handle = bo->handle;
   if (!xd_ioctl(dev, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &mo))
      bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, mo.offset);
   if (bo->map == MAP_FAILED)
      bo->map = NULL;
   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[bo->heap], bo->va_size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   if (!bo->va) {
      xd_bo_destroy(dev, bo);
      free(used);
      return NULL;
   }
   /* XD_DEBUG_HANG=1: leave the pages unmapped, so the render job's depth
    * store faults and the 3D pass stalls (the kernel's recovery test) */
   const bool hang = getenv("XD_DEBUG_HANG") && atoi(getenv("XD_DEBUG_HANG"));
   for (unsigned p = 0, i = 0; p < dpages + spages && !hang; ++p) {
      if (!used[p])
         continue;
      struct drm_pvr_ioctl_vm_map_args m = {
         .vm_context_handle = dev->vm,
         .device_addr = bo->va + (uint64_t)p * XD_PAGE,   /* stencil pages follow at dspan */
         .handle = bo->handle,
         .offset = (uint64_t)i++ * XD_PAGE,
         .size = XD_PAGE,
      };

      if (xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m)) {
         xd_bo_destroy(dev, bo);
         free(used);
         return NULL;
      }
      bo->pages[bo->npages++] = m.device_addr;
      bo->span[p] = i;   /* i: already counted, 1 + the page */
   }
   /* without the mapping (XD_DEBUG_HANG) the CPU view keeps the order */
   for (unsigned p = 0, i = 0; p < dpages + spages && hang; ++p)
      if (used[p])
         bo->span[p] = ++i;
   free(used);
   return bo;
}

/* A buffer a queued job still uses is freed once that job has run (the
 * timeline is not queried here: submissions and waits reap them). */
void
xd_bo_destroy(struct xd_device *dev, struct xd_bo *bo)
{
   if (!bo)
      return;
   if (bo->busy && dev->rctx) {
      simple_mtx_lock(&dev->sync_lock);
      if (bo->busy > dev->done) {
         struct xd_zombie z = { bo, bo->busy };
         util_dynarray_append(&dev->zombies, struct xd_zombie, z);
         simple_mtx_unlock(&dev->sync_lock);
         return;
      }
      simple_mtx_unlock(&dev->sync_lock);
   }
   xd_bo_free(dev, bo);
}

/* a buffer whose jobs have run: into the cache, or released */
static void
xd_bo_free(struct xd_device *dev, struct xd_bo *bo)
{
   if (bo->cacheable && !bo->va_size)
      xd_bo_cache_put(dev, bo);
   else
      xd_bo_release(dev, bo);
}

static void
xd_bo_release(struct xd_device *dev, struct xd_bo *bo)
{
   if (bo->va_size) {   /* mapped page by page */
      for (unsigned i = 0; i < bo->npages; ++i) {
         struct drm_pvr_ioctl_vm_unmap_args pu = {
            .vm_context_handle = dev->vm, .device_addr = bo->pages[i], .size = XD_PAGE,
         };
         xd_ioctl(dev, DRM_IOCTL_PVR_VM_UNMAP, &pu);
      }
      if (bo->va && !dev->fresh_va) {
         simple_mtx_lock(&dev->lock);
         util_vma_heap_free(&dev->heap[bo->heap], bo->va, bo->va_size);
         simple_mtx_unlock(&dev->lock);
      }
      if (bo->map)
         munmap(bo->map, bo->size);
      struct drm_gem_close pcl = { .handle = bo->handle };
      xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &pcl);
      free(bo->pages);
      free(bo->span);
      free(bo);
      return;
   }

   struct drm_pvr_ioctl_vm_unmap_args u = {
      .vm_context_handle = dev->vm,
      .device_addr = bo->va,
      .size = bo->size,
   };
   struct drm_gem_close cl = { .handle = bo->handle };

   xd_ioctl(dev, DRM_IOCTL_PVR_VM_UNMAP, &u);
   if (!dev->fresh_va) {
      simple_mtx_lock(&dev->lock);
      util_vma_heap_free(&dev->heap[bo->heap], bo->va, bo->size);
      simple_mtx_unlock(&dev->lock);
   }
   if (bo->map)
      munmap(bo->map, bo->size);
   xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
   free(bo);
}

int
xd_submit_compute(struct xd_device *dev, uint64_t stream_va)
{
   /* compute jobs run in their ioctl: the queued renders go first */
   xd_wait_point(dev, xd_last_point(dev), -1);
   struct xd_apple_compute cmd = {
      .magic = XD_APPLE_COMPUTE_MAGIC,
      .vm_context_handle = dev->vm,
      .stream_va = stream_va,
   };
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE,
      .sync_ops = { .stride = sizeof(struct drm_pvr_sync_op) },
      .cmd_stream = (uintptr_t)&cmd,
      .cmd_stream_len = sizeof(cmd),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = { .stride = sizeof(job), .count = 1, .array = (uintptr_t)&job },
   };

   return xd_ioctl(dev, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
}

int
xd_submit_render(struct xd_device *dev, const struct xd_apple_render *r, uint64_t *point)
{
   struct xd_apple_render cmd = *r;
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_GEOMETRY,
      .sync_ops = { .stride = sizeof(struct drm_pvr_sync_op) },
      .cmd_stream = (uintptr_t)&cmd,
      /* the 64-byte command unless there is a depth buffer (kernels before
       * patch 0036 take only that) */
      .cmd_stream_len = r->flags & (XD_RENDER_CLIENT_PROGRAMS | XD_RENDER_STENCIL_SEPARATE)
                           ? sizeof(cmd)
                           : r->flags & XD_RENDER_OCCLUSION
                           ? offsetof(struct xd_apple_render, bg_prog)
                           : r->flags & (XD_RENDER_SCISSOR | XD_RENDER_DEPTH_BIAS)
                           ? offsetof(struct xd_apple_render, oclqry_va)
                           : r->flags & (XD_RENDER_DEPTH_LOAD | XD_RENDER_DEPTH_STORE |
                                         XD_RENDER_STENCIL_LOAD | XD_RENDER_STENCIL_STORE)
                           ? offsetof(struct xd_apple_render, scissor_va)
                           : offsetof(struct xd_apple_render, depth_va),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = { .stride = sizeof(job), .count = 1, .array = (uintptr_t)&job },
   };

   /* pvr_apple.h's layout (patch 0057's static_asserts) */
   STATIC_ASSERT(offsetof(struct xd_apple_render, oclqry_va) == 96);
   STATIC_ASSERT(offsetof(struct xd_apple_render, bg_prog) == 104);
   STATIC_ASSERT(offsetof(struct xd_apple_render, eot_prog) == 120);
   STATIC_ASSERT(offsetof(struct xd_apple_render, samples) == 128);
   STATIC_ASSERT(offsetof(struct xd_apple_render, stencil_va) == 144);
   STATIC_ASSERT(sizeof(struct xd_apple_render) == 152);
   cmd.magic = XD_APPLE_RENDER_MAGIC;
   *point = 0;
   if (!dev->rctx) {
      cmd.vm_context_handle = dev->vm;
      return xd_ioctl(dev, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
   }

   /* queued: the context's VM; the job signals the next timeline point.
    * Points must be queued in order, so the lock spans the ioctl. */
   struct drm_pvr_sync_op op = {
      .handle = dev->timeline,
      .flags = DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ | DRM_PVR_SYNC_OP_FLAG_SIGNAL,
   };
   int err;

   cmd.vm_context_handle = 0;
   job.context_handle = dev->rctx;
   job.sync_ops.count = 1;
   job.sync_ops.array = (uintptr_t)&op;
   /*
    * At most XD_MAX_QUEUED renders queued: the CPU ran ahead of the GPU by
    * a hundred passes and more, and every query of the timeline (and the
    * kernel's adding of a point) walks its chain of unsignalled points:
    * three quarters of the CPU time in drm_syncobj_query_ioctl with 20
    * passes a frame.
    */
   const uint64_t last = xd_last_point(dev);
   simple_mtx_lock(&dev->sync_lock);
   const uint64_t done = dev->done;
   simple_mtx_unlock(&dev->sync_lock);
   if (last >= done + XD_MAX_QUEUED)
      xd_wait_point(dev, last + 1 - XD_MAX_QUEUED, -1);
   simple_mtx_lock(&dev->sync_lock);
   op.value = dev->submitted + 1;
   err = xd_ioctl(dev, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
   if (!err) {
      dev->submitted = op.value;
      *point = op.value;
      if (util_dynarray_num_elements(&dev->zombies, struct xd_zombie)) {
         dev->done = MAX2(dev->done, xd_query_point(dev));
         xd_reap(dev);
      }
   }
   simple_mtx_unlock(&dev->sync_lock);
   return err;
}
