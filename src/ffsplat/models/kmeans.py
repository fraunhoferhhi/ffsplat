"""Deterministic k-means: torchpq's KMeans with a reproducible centroid update and a race-free label kernel."""

import cupy as cp
import torch
from torchpq.clustering import KMeans as TorchpqKMeans

# One thread per data point scans all centroids in index order. The distance arithmetic is torchpq's
# (max_sim.cu: thread_nseuclidean / thread_nmanhattan, fast-math), so the distances are bit-identical to its kernel.
_LABELS_CU = r"""
extern "C" __global__ void labels(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ vals, long long* __restrict__ inds, int M, int N) {
  // A: data [K, M], B: centroids [K, N]
  __shared__ float4 tile[64][KP / 4];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a[KP];
#pragma unroll
  for (int k = 0; k < KP; k++) a[k] = (k < K && i < M) ? A[(long long)k * M + i] : 0.f;
  float best = __int_as_float(0xff800000);  // -inf
  int arg = 0, arg_key = -1;
  for (int t0 = 0; t0 < N; t0 += 64) {
    for (int e = threadIdx.x; e < 64 * KP; e += blockDim.x) {
      const int c = e / KP, k = e % KP;
      ((float*)tile)[e] = (k < K && t0 + c < N) ? B[(long long)k * N + t0 + c] : 0.f;
    }
    __syncthreads();
    for (int c = 0; c < min(64, N - t0); c++) {
      float acc = 0.f;
#pragma unroll
      for (int q = 0; q < KP / 4; q++) {
        const float4 b = tile[c][q];
        STEP(a[4 * q] - b.x); STEP(a[4 * q + 1] - b.y); STEP(a[4 * q + 2] - b.z); STEP(a[4 * q + 3] - b.w);
      }
      // Exact ties go to the centroid torchpq's kernel keeps when its race does not hit (measured on an RTX 4090):
      // the last block of 128 centroids, in it the lowest group of 8, in that the last one.
      const int n = t0 + c, key = (n & ~127) | ((15 - ((n >> 3) & 15)) << 3) | (n & 7);
      if (acc > best || (acc == best && key > arg_key)) { best = acc; arg = n; arg_key = key; }  // NaN never wins
    }
    __syncthreads();
  }
  if (i < M) { vals[i] = best; inds[i] = arg; }
}
"""
_STEPS = {
    "euclidean": "#define STEP(x) { const float d = (x); acc = fmaf(-d, d, acc); }",
    "manhattan": "#define STEP(x) { acc -= fabsf(x); }",
}
_LABEL_KERNELS: dict[tuple[str, int], cp.RawKernel] = {}


class KMeans(TorchpqKMeans):
    """torchpq's KMeans (float32; on CUDA euclidean or manhattan) whose result does not change from run to run.

    torchpq sums the members of each cluster with float ``atomicAdd`` (``compute_centroids.cu``), so the summation
    order and with it the codebook vary between runs. Its label kernel (``max_sim.cu``, ``reduce_dim_2``) merges the
    blocks of 128 centroids with an atomic max on the distance followed by a plain read and write of the index, so a
    block with a farther centroid can overwrite the index of a nearer one. Both are replaced here.
    """

    def compute_centroids(self, data: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Mean of each cluster from stable-sorted float64 prefix sums; empty clusters get 0, as in torchpq.

        data [d, n], labels [n] -> centroids [d, n_clusters]
        """
        counts = torch.bincount(labels, minlength=self.n_clusters)
        ends = torch.cumsum(counts, 0)  # exclusive end of each cluster's run in the sorted order
        prefix = torch.cumsum(data[:, torch.argsort(labels, stable=True)].double(), dim=1)
        prefix = torch.cat([torch.zeros_like(prefix[:, :1]), prefix], dim=1)  # prefix[:, i]: sum of the first i
        sums = prefix[:, ends] - prefix[:, ends - counts]
        return torch.where(counts > 0, sums / counts.clamp(min=1), 0.0).to(data.dtype)

    def get_labels(self, data: torch.Tensor, centroids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Highest similarity (negative distance) of each point over all centroids and its centroid index.

        data [d, m], centroids [d, n] -> ([m], [m])
        """
        if not data.is_cuda:  # torchpq's CPU path squares data and centroids in place (euc_sim inplace=True)
            chunk = max(1, 2**26 // centroids.shape[1])  # points per [chunk, n] similarity block (256 MB)
            parts = [self.sim(part, centroids).max(dim=-1) for part in data.split(chunk, dim=1)]
            return torch.cat([vals for vals, _ in parts]), torch.cat([inds for _, inds in parts])
        (d, m), n = data.shape, centroids.shape[1]
        key = (self.distance, d)
        if key not in _LABEL_KERNELS:  # fast-math as in torchpq (flush-to-zero), for bit-identical distances
            src = f"#define K {d}\n#define KP {(d + 3) // 4 * 4}\n{_STEPS[self.distance]}\n{_LABELS_CU}"
            _LABEL_KERNELS[key] = cp.RawKernel(src, "labels", options=("--use_fast_math",))
        data, centroids = data.float().contiguous(), centroids.float().contiguous()  # the kernel reads float32
        vals = torch.empty(m, device=data.device)
        inds = torch.empty(m, device=data.device, dtype=torch.long)
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(data.device).cuda_stream)
        with cp.cuda.Device(data.device.index), stream:
            args = (data.data_ptr(), centroids.data_ptr(), vals.data_ptr(), inds.data_ptr(), cp.int32(m), cp.int32(n))
            _LABEL_KERNELS[key](((m + 127) // 128,), (128,), args)
        return vals, inds
