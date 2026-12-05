"""Cache text-refiner intermediates and prefix attention outputs within a chunk.

Keeps the existing compiled kernels, operator dispatch and source line numbers.
This cache does not cover every prefix Q/K/V projection or FFN. Refill each chunk.
"""
import ast
import hashlib


FLASH = 'torch.ops.flash_attn._flash_attn_forward.default'


def names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def call_name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ''


def plan(source):
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'call']
    if len(functions) != 1:
        raise ValueError('one generated full-model call required')
    fn = functions[0]
    blocks = [n for n in ast.walk(fn) if isinstance(n, ast.With)]
    # The device guard contains the generated straight-line schedule.
    bodies = [n.body for n in blocks if sum(isinstance(s, ast.Assign) for s in n.body) > 100]
    if len(bodies) != 1:
        raise ValueError('expected one straight-line device schedule')
    body = bodies[0]
    flash = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and call_name(n) == FLASH]
    flash.sort(key=lambda n:n.lineno)
    if len(flash) != 102:
        raise ValueError(f'expected two refiner plus 100 prefix attention calls, got {len(flash)}')
    # The first two are text-only refiner. Extract its actual symbolic extent.
    first_result = next(s.targets[0].id for s in body if isinstance(s, ast.Assign) and s.value is flash[0])
    output = next(s.targets[0].id for s in body if isinstance(s, ast.Assign)
                  and isinstance(s.value, ast.Subscript) and ast.unparse(s.value) == first_result+'[0]')
    assertion = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and call_name(n)=='assert_size_stride'
                     and n.args and isinstance(n.args[0],ast.Name) and n.args[0].id==output)
    shape = assertion.args[1]
    if not isinstance(shape,ast.Tuple) or len(shape.elts)!=4 or not isinstance(shape.elts[1],ast.Name):
        raise ValueError('text attention shape ABI changed')
    symbol = shape.elts[1].id
    # The final refiner normalization is fused into the packed scatter. Keep
    # that scatter and cache only its two input intermediates (plus live aliases).
    ends = [i for i,s in enumerate(body) if any(isinstance(n,ast.Call)
            and 'fused_rms_norm_index_copy_new_zeros' in call_name(n) for n in ast.walk(s))]
    if len(ends)!=1 or body[ends[0]].lineno<=flash[1].lineno or body[ends[0]].lineno>=flash[2].lineno:
        raise ValueError('cannot uniquely isolate text refinement from video')
    end = ends[0]
    prefix = body[:end]
    text = set()
    # Conservative buffer closure, excluding streams, weights and scalar names.
    # Independent camera/time/audio instructions stay outside the cache branch.
    for s in prefix:
        if symbol in names(s):
            text |= {n for n in names(s) if n.startswith('buf')}
    changed = True
    while changed:
        previous = set(text)
        for s in prefix:
            ns = names(s)
            if ns & text:
                text |= {n for n in ns if n.startswith('buf')}
        changed = text != previous
    selected = [s for s in prefix if names(s) & text]
    if not selected or any(isinstance(s,(ast.If,ast.For,ast.While,ast.Try)) for s in selected):
        raise ValueError('unsupported text schedule')
    # No non-text model input can enter the selected computation. Weight args
    # are discovered from the emitted schedule, not invented from a fixture.
    args = sorted({n for s in selected for n in names(s) if n.startswith('arg')})
    if any(any(isinstance(n,ast.Call) and ('c10d' in call_name(n) or 'sdpa' in call_name(n))
               for n in ast.walk(s)) for s in selected):
        raise ValueError('text region unexpectedly contains distributed/video work')
    alive = set()
    for s in selected:
        for n in ast.walk(s):
            if isinstance(n,ast.Name) and n.id in text:
                if isinstance(n.ctx,ast.Store): alive.add(n.id)
                elif isinstance(n.ctx,ast.Del): alive.discard(n.id)
    used_later = {n for s in body[end:] for n in names(s)}
    live = sorted(alive & used_later)
    if not live or len(live)>12:
        raise ValueError(f'unexpected text live outputs: {live}')
    return tree, fn, body, selected, end, live, flash, dict(
        text_symbol=symbol, text_statement_count=len(selected), text_inputs=args,
        text_live_outputs=live, flash_calls=len(flash), prefix_attention_calls=100,
        source_sha256=hashlib.sha256(source.encode()).hexdigest())


class PrefixBank:
    """Per-rank, single-model/single-scene fixed-shape cache; fill per chunk.

    Python mode is read during graph construction only. The worker selects a
    separately captured fill graph for denoise[0], then reuse graphs for 1..3
    and refresh. Cached outputs are cloned so Inductor's storage recycling
    cannot overwrite the cache. No approximate comparisons/tolerances here.
    """
    def __init__(self):
        self.mode = 'bypass'
        self.values = {}
        self.prepared = set()
        self.bindings = []
        self.last_chunk = None
        self.ordinal = None
        self.session = None

    def bind_session(self, token):
        if self.session is not None or self.values:
            raise RuntimeError('single-use session cache')
        self.session = token

    def begin_chunk(self, token, chunk):
        if token != self.session or self.ordinal not in (None,5):
            raise RuntimeError('wrong session or incomplete chunk cache')
        if self.last_chunk is not None and chunk <= self.last_chunk:
            raise RuntimeError('cache request replay requires explicit test checkpoint restore')
        self.last_chunk, self.ordinal = chunk, 0

    def next_pass(self, refresh=False):
        if self.ordinal is None or self.ordinal>=5 or bool(refresh)!=(self.ordinal==4):
            raise RuntimeError('cache denoise/refresh order changed')
        mode='fill' if self.ordinal==0 else 'reuse'
        self.ordinal+=1
        return mode

    def store(self, key, values):
        if self.mode!='fill':
            raise RuntimeError('cache write outside prefill capture')
        if key not in self.values:
            import torch
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('cache allocation must precede graph capture')
            self.values[key] = tuple(v.detach().clone() for v in values)
        else:
            targets=self.values[key]
            if len(targets)!=len(values): raise RuntimeError('cache arity changed')
            for t,v in zip(targets,values):
                if (t.shape,t.stride(),t.dtype,t.device)!=(v.shape,v.stride(),v.dtype,v.device):
                    raise RuntimeError('cache specialization changed')
                t.copy_(v)
        self.prepared.add(key)

    def fetch(self, key):
        if self.mode!='reuse' or key not in self.prepared:
            raise RuntimeError('prefix cache reuse before current prefill')
        return tuple(t.clone() for t in self.values[key])

    def flash(self, key, fn, *args, **kwargs):
        if self.mode=='bypass':return fn(*args,**kwargs)
        if self.mode=='reuse':return self.fetch(key)
        if self.mode!='fill':raise RuntimeError('unknown cache mode')
        result=fn(*args,**kwargs)
        # Only [0] is consumed by this verified inference wrapper. Preserve a
        # one-element tuple; never silently substitute unused RNG/LSE outputs.
        self.store(key,(result[0],))
        return result
