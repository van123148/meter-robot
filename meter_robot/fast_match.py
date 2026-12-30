"""Fast exact L2 descriptor matching (GPU/BLAS) and per-frame caching helpers."""
from contextvars import ContextVar
import hashlib
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - electrical-lite runs without torch
    torch = None

_FRAME_CACHE: ContextVar = ContextVar("meter_frame_fast_cache", default=None)
from .observation_deadline import enter_deadline as enter_deadline, exit_deadline as exit_deadline, over_deadline as over_deadline

def frame_cache():
    """Return the active per-frame cache dict, or None outside a frame scope."""
    return _FRAME_CACHE.get()


def enter_frame_cache():
    """Start a per-frame cache if one is not already active; return token or None."""
    if _FRAME_CACHE.get() is not None:
        return None
    return _FRAME_CACHE.set({})


def exit_frame_cache(token):
    if token is not None:
        _FRAME_CACHE.reset(token)


def image_digest(image):
    arr = np.ascontiguousarray(image)
    return (hashlib.blake2b(arr, digest_size=16).digest(), arr.shape, arr.dtype.str)


def frame_proposals(detector, image, settings, run):
    """Cache only decoded proposals. Never retain torch results or reuse another frame."""
    from copy import deepcopy
    cache = frame_cache()
    if cache is None or not isinstance(image, np.ndarray):
        return run()
    key = ("proposals", id(detector), settings, image_digest(image))
    if key not in cache:
        cache[key] = run()
    # Later localization stages refine dictionaries and boxes in place.
    return deepcopy(cache[key])


def byte_percentiles(gray, ranks):
    """Linear quantiles of a byte-valued image, including non-contiguous crops."""
    if gray.dtype != np.uint8 or not gray.size:
        return np.percentile(gray, ranks)
    cdf = np.bincount(gray.ravel(), minlength=256).cumsum()
    pos = (np.asarray(ranks, dtype=float) / 100.) * (gray.size - 1)
    lower = np.floor(pos)
    a = cdf.searchsorted(lower, side="right")
    b = cdf.searchsorted(np.ceil(pos), side="right")
    t = pos - lower
    return np.where(t < .5, a + (b-a)*t, b - (b-a)*(1.-t))


class DescriptorBank:
    """Exact L2 k-NN descriptor matcher backed by PyTorch (CUDA if available, else CPU)."""

    def __init__(self, descriptors, owners, device=None, chunk_size=65536):
        desc = np.ascontiguousarray(descriptors, dtype=np.float32)
        owners_arr = np.asarray(owners, dtype=np.int64)
        self.owners_np = owners_arr
        self.chunk_size = chunk_size
        self.n_bank = len(desc)

        # Precompute per-owner local index offsets so global bank indices map
        # cleanly back to each owner's slice (same order as `owners == idx`).
        self.owner_global_idx = {}
        local_idx = np.empty(len(owners_arr), dtype=np.int64)
        if len(owners_arr):
            max_owner = int(owners_arr.max())
            for idx in range(max_owner + 1):
                pos = np.flatnonzero(owners_arr == idx)
                if len(pos):
                    self.owner_global_idx[idx] = pos
                    local_idx[pos] = np.arange(len(pos), dtype=np.int64)
        self.local_idx_np = local_idx

        self._use_torch = torch is not None and len(desc) > 0
        if self._use_torch:
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device)
            # Respect the process precision setting. This matcher is lazy.
            # Changing CUDA matmul flags here changed all later OCR and pose
            # predictions according to the order frames reached the reader.
            self.bank_t = torch.from_numpy(desc).to(self.device)
            self.bank_norm2 = (self.bank_t * self.bank_t).sum(dim=1)
        else:
            self.device = None
            self.bank_np = desc
            self.bank_norm2_np = (desc * desc).sum(axis=1)

    def _query_to_tensor(self, desc):
        arr = np.ascontiguousarray(desc, dtype=np.float32)
        t = torch.from_numpy(arr).to(self.device)
        n2 = (t * t).sum(dim=1)
        return t, n2

    def bank_to_query_knn2_ratio(self, query_desc, ratio, omit_owners=None):
        """For every descriptor in the bank, find top-2 in query_desc and apply Lowe's ratio test.

        Returns dict[owner_idx -> (global_idx_arr, local_idx_arr, train_idx_arr, dist_arr)].
        """
        if query_desc is None or len(query_desc) < 2 or self.n_bank == 0:
            return {}
        r2 = float(ratio) ** 2
        if not self._use_torch:
            return self._bank_to_query_numpy(query_desc, r2, omit_owners)

        with torch.inference_mode():
            q_t, q_n2 = self._query_to_tensor(query_desc)
            q_t_T = q_t.T
            keep_global = []
            keep_train = []
            keep_d1 = []
            for start in range(0, self.n_bank, self.chunk_size):
                end = min(self.n_bank, start + self.chunk_size)
                b_chunk = self.bank_t[start:end]
                b_n2 = self.bank_norm2[start:end]
                d2 = torch.addmm(q_n2.unsqueeze(0), b_chunk, q_t_T, alpha=-2.0, beta=1.0)
                d2.add_(b_n2.unsqueeze(1)).clamp_(min=0.0)
                vals, idxs = torch.topk(d2, k=2, dim=1, largest=False)
                good = vals[:, 0] < r2 * vals[:, 1]
                pos = torch.nonzero(good, as_tuple=False).squeeze(1)
                if pos.numel():
                    keep_global.append((pos + start).cpu().numpy())
                    keep_train.append(idxs[pos, 0].cpu().numpy())
                    keep_d1.append(torch.sqrt(vals[pos, 0]).cpu().numpy())

        if not keep_global:
            return {}
        g_idx = np.concatenate(keep_global)
        t_idx = np.concatenate(keep_train)
        dists = np.concatenate(keep_d1)
        owners = self.owners_np[g_idx]
        locals_ = self.local_idx_np[g_idx]

        grouped = {}
        omit = set(omit_owners) if omit_owners else None
        order = np.argsort(owners, kind="mergesort")
        owners_s = owners[order]
        g_s = g_idx[order]
        l_s = locals_[order]
        t_s = t_idx[order]
        d_s = dists[order]
        splits = np.flatnonzero(np.diff(owners_s)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(owners_s)]
        for s, e in zip(starts, ends):
            o = int(owners_s[s])
            if omit and o in omit:
                continue
            grouped[o] = (g_s[s:e], l_s[s:e], t_s[s:e], d_s[s:e])
        return grouped

    def _bank_to_query_numpy(self, query_desc, r2, omit_owners):
        q = np.ascontiguousarray(query_desc, dtype=np.float32)
        q_n2 = (q * q).sum(axis=1)
        grouped = {}
        omit = set(omit_owners) if omit_owners else None
        for o, g_pos in self.owner_global_idx.items():
            if omit and o in omit:
                continue
            b = self.bank_np[g_pos]
            d2 = np.maximum(0.0, self.bank_norm2_np[g_pos, None] + q_n2[None, :] - 2.0 * (b @ q.T))
            part = np.argpartition(d2, 1, axis=1)[:, :2]
            rows = np.arange(len(b))
            v0 = d2[rows, part[:, 0]]
            v1 = d2[rows, part[:, 1]]
            swap = v1 < v0
            best_i = np.where(swap, part[:, 1], part[:, 0])
            best_v = np.where(swap, v1, v0)
            sec_v = np.where(swap, v0, v1)
            mask = best_v < r2 * sec_v
            if np.any(mask):
                li = np.flatnonzero(mask)
                grouped[o] = (g_pos[li], li, best_i[li], np.sqrt(best_v[li]))
        return grouped

    def owner_to_query_knn2_ratio(self, owner_idx, query_desc, ratio):
        """Exact top-2 ratio test for a single bank owner against query_desc.

        Returns (local_idx_arr, train_idx_arr, dist_arr).
        """
        g_pos = self.owner_global_idx.get(int(owner_idx))
        if g_pos is None or query_desc is None or len(query_desc) < 2:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float32)
        r2 = float(ratio) ** 2
        if not self._use_torch:
            q = np.ascontiguousarray(query_desc, dtype=np.float32)
            q_n2 = (q * q).sum(axis=1)
            b = self.bank_np[g_pos]
            d2 = np.maximum(0.0, self.bank_norm2_np[g_pos, None] + q_n2[None, :] - 2.0 * (b @ q.T))
            part = np.argpartition(d2, 1, axis=1)[:, :2]
            rows = np.arange(len(b))
            v0 = d2[rows, part[:, 0]]
            v1 = d2[rows, part[:, 1]]
            swap = v1 < v0
            best_i = np.where(swap, part[:, 1], part[:, 0])
            best_v = np.where(swap, v1, v0)
            sec_v = np.where(swap, v0, v1)
            mask = best_v < r2 * sec_v
            li = np.flatnonzero(mask)
            return li, best_i[li], np.sqrt(best_v[li])

        with torch.inference_mode():
            q_t, q_n2 = self._query_to_tensor(query_desc)
            pos_t = torch.from_numpy(g_pos).to(self.device)
            b = self.bank_t.index_select(0, pos_t)
            b_n2 = self.bank_norm2.index_select(0, pos_t)
            d2 = torch.addmm(q_n2.unsqueeze(0), b, q_t.T, alpha=-2.0, beta=1.0)
            d2.add_(b_n2.unsqueeze(1)).clamp_(min=0.0)
            vals, idxs = torch.topk(d2, k=2, dim=1, largest=False)
            good = vals[:, 0] < r2 * vals[:, 1]
            li = torch.nonzero(good, as_tuple=False).squeeze(1)
            if not li.numel():
                empty = np.empty(0, dtype=np.int64)
                return empty, empty, np.empty(0, dtype=np.float32)
            return (
                li.cpu().numpy(),
                idxs[li, 0].cpu().numpy(),
                torch.sqrt(vals[li, 0]).cpu().numpy(),
            )

    def vote_owners(self, query_desc, num_owners, *, k=3, use_top=2, dist_thresh=260.0, unique_per_query=False):
        """For every descriptor in query_desc, find top-k in bank and vote for owners."""
        votes = np.zeros(num_owners, dtype=np.int64)
        if query_desc is None or len(query_desc) == 0 or self.n_bank == 0:
            return votes
        k_eff = min(k, self.n_bank)
        thresh2 = float(dist_thresh) ** 2

        if not self._use_torch:
            q = np.ascontiguousarray(query_desc, dtype=np.float32)
            q_n2 = (q * q).sum(axis=1)
            d2 = np.maximum(0.0, q_n2[:, None] + self.bank_norm2_np[None, :] - 2.0 * (q @ self.bank_np.T))
            part = np.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
            rows = np.arange(len(q))[:, None]
            vals = d2[rows, part]
            order = np.argsort(vals, axis=1)
            top_idx = np.take_along_axis(part, order, axis=1)
            top_val = np.take_along_axis(vals, order, axis=1)
        else:
            with torch.inference_mode():
                q_t, q_n2 = self._query_to_tensor(query_desc)
                best_vals = None
                best_idxs = None
                for start in range(0, self.n_bank, self.chunk_size):
                    end = min(self.n_bank, start + self.chunk_size)
                    b_chunk = self.bank_t[start:end]
                    b_n2 = self.bank_norm2[start:end]
                    d2 = torch.addmm(b_n2.unsqueeze(0), q_t, b_chunk.T, alpha=-2.0, beta=1.0)
                    d2.add_(q_n2.unsqueeze(1)).clamp_(min=0.0)
                    kc = min(k_eff, end - start)
                    v, i = torch.topk(d2, k=kc, dim=1, largest=False)
                    i = i + start
                    if best_vals is None:
                        best_vals, best_idxs = v, i
                    else:
                        cat_v = torch.cat((best_vals, v), dim=1)
                        cat_i = torch.cat((best_idxs, i), dim=1)
                        best_vals, sel = torch.topk(cat_v, k=k_eff, dim=1, largest=False)
                        best_idxs = torch.gather(cat_i, 1, sel)
                top_val = best_vals.cpu().numpy()
                top_idx = best_idxs.cpu().numpy()

        top_val = top_val[:, :use_top]
        top_idx = top_idx[:, :use_top]
        owners = self.owners_np[top_idx]
        valid = top_val < thresh2
        if unique_per_query:
            for row_o, row_v in zip(owners, valid):
                seen = set()
                for o, ok in zip(row_o, row_v):
                    if ok and int(o) not in seen:
                        seen.add(int(o))
                        votes[int(o)] += 1
        else:
            np.add.at(votes, owners[valid], 1)
        return votes
