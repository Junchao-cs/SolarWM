"""Coalesce exact dense aliases and batch boundary copies.

No GEMM split, precision change or prefix/video repartition. The mixed shard is
included in the same byte-preserving copy optimization as the other ranks.
Non-dense views retain their exact original extent; never fill storage gaps.
"""
import math
from ..compile import prefix_dependencies as base


def dense(shape, strides):
    if math.prod(shape) == 0:
        return False
    expected = 1
    for stride, size in sorted((s, n) for n, s in zip(shape, strides) if n > 1):
        if stride != expected:
            return False
        expected *= size
    return True


def intervals(rows):
    """Exact union only: disjoint gaps must remain separate copies."""
    result = []
    for start, stop in sorted(rows):
        if stop <= start:
            raise ValueError('empty/reversed span')
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(stop, result[-1][1]))
        else:
            result.append((start, stop))
    return result


def compact(values):
    groups = {}
    for x in values:
        key = (x.untyped_storage()._cdata, x.dtype, x.device)
        groups.setdefault(key, []).append(x)
    views = []
    layout = []
    for group in groups.values():
        packed, irregular = [], []
        seen = set()
        for x in group:
            desc = (tuple(x.shape), tuple(x.stride()), x.storage_offset())
            if desc in seen:
                continue
            seen.add(desc)
            if dense(x.shape, x.stride()):
                packed.append((x.storage_offset(), x.storage_offset() + x.numel()))
            else:
                irregular.append(x)
        merged = intervals(packed)
        x = group[0]
        for start, stop in merged:
            if start < 0 or stop * x.element_size() > x.untyped_storage().nbytes():
                raise ValueError('span outside source storage')
            views.append(x.as_strided((stop-start,), (1,), start))
        views.extend(irregular)
        layout.append((str(x.dtype), merged, [(tuple(z.shape), tuple(z.stride()), z.storage_offset()) for z in irregular]))
    return views, layout


class PrefixBank(base.PrefixBank):
    def __init__(self):
        super().__init__()
        self.compact_enabled = False
        self.copy_reports = {}
        self.copy_layouts = {}

    def boundary(self, key, values):
        if not self.compact_enabled:
            return super().boundary(key, values)
        if not self.boundary_enabled or self.mode == 'bypass':
            return
        import torch
        views, layout = compact(values)
        key = 'compact-' + key
        if self.mode == 'fill':
            if key not in self.values:
                if any(x.is_cuda for x in views) and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError('new compact buffer during capture')
                self.values[key] = tuple(torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device) for x in views)
                self.copy_layouts[key] = layout
                self.copy_reports[key] = dict(original_views=len(values), compact_views=len(views),
                    original_bytes=sum(x.numel()*x.element_size() for x in values),
                    compact_bytes=sum(x.numel()*x.element_size() for x in views))
            self.prepared.add(key)
        elif self.mode != 'reuse' or key not in self.prepared:
            raise RuntimeError('compact copy reuse before fill')
        if self.copy_layouts[key] != layout:
            raise RuntimeError('compact alias layout changed')
        saved = self.values[key]
        if len(saved) != len(views) or any((a.shape, a.stride(), a.dtype, a.device) !=
                (b.shape, b.stride(), b.dtype, b.device) for a, b in zip(saved, views)):
            raise RuntimeError('compact view specialization changed')
        dst, src = (saved, views) if self.mode == 'fill' else (views, saved)
        # Different dtype groups must not rely on foreach promotion semantics.
        buckets = {}
        for a, b in zip(dst, src):
            buckets.setdefault((a.device, a.dtype), ([], []))
            aa, bb = buckets[(a.device, a.dtype)]
            aa.append(a); bb.append(b)
        for aa, bb in buckets.values():
            # Irregular views can overlap dense spans. Never dispatch competing
            # writes in one foreach kernel, even when their intended bytes agree.
            occupied = {}
            overlap = False
            for x in aa:
                if not x.numel():
                    continue
                lo = x.storage_offset()
                hi = lo + 1 + sum((n-1)*s for n, s in zip(x.shape, x.stride()))
                spans = occupied.setdefault(x.untyped_storage()._cdata, [])
                overlap |= any(lo < b and a < hi for a, b in spans)
                spans.append((lo, hi))
            if overlap:
                for a, b in zip(aa, bb): a.copy_(b)
            else:
                torch._foreach_copy_(aa, bb)
