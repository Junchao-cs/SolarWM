"""Keep retrieval global and rebase only the current video window, not the anchor or bank."""
from contextlib import contextmanager

def participating_rows(index, selected):
    if type(index) is not int or index < 0:
        raise ValueError('nonnegative integer chunk required')
    selected = tuple(selected)
    limit = max(0, index - 5) * 5
    if len(selected) != min(5, limit) or len(set(selected)) != len(selected):
        raise ValueError('exact native bank extent and uniqueness required')
    if any((type(i) is not int or not 0 <= i < limit for i in selected)):
        raise ValueError('bank must precede recent window')
    (start, stop) = (1 + limit, 1 + (index + 1) * 5)
    rows = (0,) + tuple((i + 1 for i in selected)) + tuple(range(start, stop))
    if len(rows) > 36 or len(set(rows)) != len(rows):
        raise ValueError('bounded disjoint anchor/bank/window required')
    return (start, stop, rows)

@contextmanager
def local_memory_window(views, index, selected):
    from deploy.solar_wm.shared.runtime.camera_window import local_window
    start, stop, _ = participating_rows(index, selected)
    with local_window(views, index):
        yield dict(active=index > 5, rows=range(start, stop) if index > 5 else (),
                   origin_row=start if index > 5 else None)

def select_global(forward, index):
    """Same native selector and inputs, evaluated before local camera mutation."""
    from solar.backends.minimax_h3.memory_retrieval import select_memory
    if index not in forward.selected:
        (ids, scores) = select_memory(forward.c2w, forward.K, index)
        if not forward.enabled:
            (ids, scores) = (ids[:0], scores[:0])
        forward.selected[index] = (ids, scores)
    (ids, _) = forward.selected[index]
    selected = tuple((int(i) for i in ids))
    participating_rows(index, selected)
    return selected
