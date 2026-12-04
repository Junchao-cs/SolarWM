"""Resident fill, carry and reuse graphs for fixed-prefix inference."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from ..compile.geometry import PrefixBank, transform
from .session_cursor import SessionCursor
from deploy.solar_wm.backends.standard.acceleration.graph import resident as base


@contextmanager
def transformed(bank, operators, directory):
    restored = []
    try:
        # Rewrite only the currently owned operator closure, then restore it.
        # Captured graphs retain their device ops; future shapes start pristine.
        for module, original, dispatch in operators.modules.values():
            cells = dict(zip(dispatch.__code__.co_freevars, dispatch.__closure__ or ()))
            if 'optimized' not in cells or cells['self'].cell_contents is not operators:
                raise RuntimeError('operator dispatch owner changed')
            cell = cells['optimized']
            phase = operators.sites[str(original.__func__.__code__.co_filename)][0].doc['phase']
            previous = cell.cell_contents
            changed = transform(previous, module, bank, phase, directory, operators)
            restored.append((cell, previous, changed))
            cell.cell_contents = changed
        if {r['phase'] for r in bank.bindings} != {'denoise', 'refresh'}:
            raise RuntimeError('both selected phases required')
        yield
    finally:
        for cell, previous, changed in reversed(restored):
            if cell.cell_contents is not changed:
                raise RuntimeError('unowned dispatch replacement during capture')
            cell.cell_contents = previous


class PrefixResidentRuntime(base.ResidentFullStudentRuntime):
    def _capture(self, slot, engine, compiler, noisy):
        import torch
        import torch.distributed as dist
        from deploy.solar_wm.backends.standard.acceleration.graph.bridge import installed_full_student_bridge
        from deploy.solar_wm.backends.standard.acceleration.graph.denoise import NativeAutocastManualFullStudentGraph
        super()._capture(slot, engine, compiler, noisy)
        original_d, original_r = slot['denoise'], slot['refresh']
        bank = PrefixBank()
        bank.bind_session('resident-shape-' + self.active['key'])
        bank.boundary_enabled = bank.compact_enabled = bank.geometry_enabled = True
        slot['prefix_bank'], slot['prefix_cursor'] = bank, SessionCursor()
        slot['prefix_extra'] = []
        directory = Path(engine.run)/f'prefix-rank{engine.rank}'/f'capture-{self.sessions}'
        owner = SimpleNamespace(pool=slot['pool'], mode='plain')
        # All ranks finish source binding before any collective Graph work.
        scope = transformed(bank, engine.steady_optim, directory)
        error = None
        try: scope.__enter__()
        except Exception as exc: error = f'{type(exc).__name__}: {exc}'
        errors = [None] * 8
        dist.all_gather_object(errors, error, group=engine.request_group)
        if any(errors):
            if error is None: scope.__exit__(None, None, None)
            raise RuntimeError('selected cache binding rejected: ' + repr(errors))
        try:
            slot['pool'].begin_chunk()
            try:
                with installed_full_student_bridge(engine.base, owner, original_d['bridge']):
                    graphs = {}
                    for mode in ('fill','carry','reuse'):
                        bank.mode = 'fill' if mode=='fill' else 'reuse'
                        bank.window_hit = mode=='reuse'
                        graph = NativeAutocastManualFullStudentGraph(original_d['call'])
                        slot['prefix_extra'].append(dict(graph=graph))
                        out = graph.capture()
                        if not torch.equal(out, original_d['first_output']):
                            raise RuntimeError('selected denoise differs from original compiled Graph')
                        graphs[mode] = graph
            finally: slot['pool'].end_chunk()
            bank.mode = 'reuse'
            candidate_r = base.capture_refresh(engine=engine, compiler=compiler, backend_owner=owner,
                denoise_bundle=original_d, cache=self._private_cache(engine.cache),
                noisy=original_d['first_output'], timestep=noisy.new_tensor(1.))
            slot['prefix_extra'].append(candidate_r)
            if not torch.equal(candidate_r['first_output'], original_r['first_output']):
                raise RuntimeError('selected refresh output differs from original')
            # Equal output does not imply equal state for the next chunk.
            # All SP ranks must accept the optimized refresh before it is used.
            mismatch = None
            for layer in range(50):
                for side, (actual, expected) in enumerate(zip(candidate_r['call'].writeback.slots[layer],
                                                             original_r['call'].writeback.slots[layer])):
                    if not torch.equal(actual, expected):
                        delta = (actual.float() - expected.float()).abs()
                        mismatch = dict(layer=layer, side=('K','V')[side],
                                        different=int((actual != expected).sum()),
                                        max_abs=float(delta.max()))
                        break
                if mismatch is not None:
                    break
            differences = [None] * 8
            dist.all_gather_object(differences, mismatch, group=engine.request_group)
            if any(d is not None for d in differences):
                raise RuntimeError(f'optimized refresh changed K/V; layout not accepted: {differences}')
            slot['refresh_route'] = 'optimized_graph'
            self.emit('selected_refresh_route', route=slot['refresh_route'], first_kv_differences=differences)
            required = {'denoise-query','denoise-history','refresh-query','refresh-history'}
            if set(bank.geometry_shadow) != required or any(v != set(range(1,50)) for v in bank.geometry_shadow.values()):
                raise RuntimeError('incomplete actual geometry equality shadow')
            slot['prefix_reference'] = (original_d, original_r)
            slot['denoise'] = dict(original_d, graph=graphs['fill'])
            slot['reuse_graph'] = graphs['reuse']
            slot['carry_graph'] = graphs['carry']
            slot['refresh'] = candidate_r
            # Every graph has one owner; retain originals for short matched
            # integration checks and dispose with the shape, never recapture.
            slot['prefix_extra'] = [original_d, original_r, dict(graph=graphs['reuse']),dict(graph=graphs['carry'])]
            self.emit('selected_prefix_shape_captured', shape_key=self.active['key'],
                      denoise_exact=True, selected_refresh_route=slot['refresh_route'],
                      optimized_refresh_kv_exact=True,
                      geometry_shadow_exact=True, optimization='v11e')
        finally:
            bank.mode = 'bypass'
            bank.geometry_enabled = False
            scope.__exit__(None, None, None)

    def _bind(self, slot, engine):
        super()._bind(slot, engine)
        slot['prefix_cursor'].bind(self.active['session'])

    def step(self, *, engine, compiler, noisy):
        if engine.index in (6,7):
            done = getattr(self, '_verified_requests', set())
            identity = (engine.condition['sha256'], engine.index)
            if identity not in done:
                result = self._verify_short(engine, compiler, noisy)
                done.add(identity); self._verified_requests = done
                return result
        return self._selected_step(engine=engine, compiler=compiler, noisy=noisy)

    def _verify_short(self, engine, compiler, noisy):
        """Matched actual request, four D outputs + final + all 100 KV tensors.

        Only two early steady chunks for each scene's first preparation; never
        inside the subsequent measured interaction session.
        """
        import json
        import torch
        import torch.distributed as dist
        from deploy.solar_wm.backends.standard.acceleration.graph.bank import rebind_conditions
        a, slot = self._active(engine, engine.index)
        index = engine.index
        d, r = slot['denoise'], slot['refresh']
        od, or_ = slot['prefix_reference']
        # Original denoise shares the exact stable input storage. Original
        # refresh has independent stable inputs/publication, so rebind it.
        rebind_conditions(or_['call'],engine.model,engine.inputs)
        wb = or_['call'].writeback
        wb.global_cache, wb.next_chunk = engine.cache, index
        or_['call'].actual_chunk = index-1
        state = dict(layers={k:list(v) for k,v in engine.cache.layers.items()},
            packed=dict(engine.cache.packed_history_by_layer), rng=engine.rng.get_state().clone(),
            global_rng=torch.cuda.get_rng_state(engine.device).clone(),
            history=d['history'].next_chunk, d_chunk=d['call'].actual_chunk,
            r_chunk=r['call'].actual_chunk, r_next=r['call'].writeback.next_chunk)
        captured = []
        original_replay = od['graph'].replay
        def observed_original():
            x = original_replay();captured.append(x.detach().clone());return x
        od['graph'].replay = observed_original
        slot['denoise'], slot['refresh'] = od, or_
        try:
            reference = super().step(engine=engine, compiler=compiler, noisy=noisy)
            expected = captured+[reference.detach().clone()]
            expected += [t.detach().clone() for layer in range(50) for t in engine.cache.layers[layer][-1][1:]]
        finally:
            od['graph'].replay = original_replay
            slot['denoise'], slot['refresh'] = d, r
        engine.cache.layers = {k:list(v) for k,v in state['layers'].items()}
        engine.cache.packed_history_by_layer = dict(state['packed'])
        engine.rng.set_state(state['rng']);torch.cuda.set_rng_state(state['global_rng'],engine.device)
        a['next_chunk'] = index
        d['history'].next_chunk = state['history']
        d['call'].actual_chunk = state['d_chunk']
        r['call'].actual_chunk = state['r_chunk']
        r['call'].writeback.next_chunk = state['r_next']
        captured = []
        graphs=(d['graph'],slot['reuse_graph'],slot['carry_graph'])
        previous=[g.replay for g in graphs]
        def observer(fn):
            def replay():
                x=fn();captured.append(x.detach().clone());return x
            return replay
        for graph,fn in zip(graphs,previous):graph.replay=observer(fn)
        try:result=self._selected_step(engine=engine,compiler=compiler,noisy=noisy)
        finally:
            for graph,fn in zip(graphs,previous):graph.replay=fn
        actual=captured+[result]
        actual += [t for layer in range(50) for t in engine.cache.layers[layer][-1][1:]]
        equal=[torch.equal(x,y) for x,y in zip(actual,expected)]
        success=len(actual)==len(expected)==105 and all(equal)
        row=dict(scene=engine.condition['scene_id'],session=engine.session_count,index=index,
                 rank=engine.rank,exact=success,equal_tensors=sum(equal),total=len(actual),
                 camera='actual existing camera policy',instrumented_not_benchmark=True)
        target=Path(engine.run)/f'prefix-verification-{engine.session_count}-{index}-r{engine.rank}.json'
        with target.open('x') as f:json.dump(row,f,indent=2)
        flags=[None]*8;dist.all_gather_object(flags,success,group=engine.request_group)
        if not all(flags):raise RuntimeError('short web prefix output/KV comparison differs')
        # The compiler emitter supplies scene/rank/sequence itself. Keep the
        # complete record in the JSON above, but do not duplicate emitter keys.
        self.emit('selected_prefix_short_exact',**{k:v for k,v in row.items()
                  if k not in ('scene','rank','sequence')})
        return result

    def _selected_step(self, *, engine, compiler, noisy):
        import torch
        from solar.backends.minimax_h3.torch_flow import scale_noise
        index = engine.index
        a, slot = self._active(engine, index)
        if torch.is_grad_enabled(): raise RuntimeError('no-grad inference required')
        try:
            if slot['denoise'] is None: self._capture(slot, engine, compiler, noisy)
            if slot['bound_session'] != a['session']: self._bind(slot, engine)
            d, r, reuse = slot['denoise'], slot['refresh'], slot['reuse_graph']
            cursor = slot['prefix_cursor']
            cursor.begin(a['session'], index)
            # Only this schedule/session's fixed denoise condition buffers survive.
            # Never retain a window's video/camera geometry past base.stage below.
            cross = index > 5
            if cross and slot.get('prefix_owner') != (a['session'], index-1):
                raise RuntimeError('missing immediately preceding prefix lease')
            counts = dict(compiler.backend_calls)
            carry=slot['carry_graph']
            graphs = (d['graph'], reuse, carry, r['graph'])
            before = tuple(g.replay_count for g in graphs)
            pool = slot['pool']; pool.begin_chunk()
            try:
                base.stage(d, cache=engine.cache, index=index, views=engine.inputs.camera_viewmats,
                           intrinsics=engine.inputs.camera_K, pool=pool)
                current = noisy
                for ordinal, timestep in enumerate(engine.schedule.timesteps):
                    mode = cursor.take()
                    d['call'].load(actual_chunk=index, noisy=current, timestep=timestep)
                    x0 = ((carry if cross else d['graph']) if mode=='fill' else reuse).replay()
                    if not bool(torch.isfinite(x0).all()): raise FloatingPointError('nonfinite cached denoise')
                    if ordinal == 3: final = x0.detach().clone()
                    else: current = scale_noise(x0, engine.random_like(x0), engine.schedule.timesteps[ordinal+1])
                cursor.take(refresh=True)
                base.replay_and_publish(r, index=index, noisy=final, timestep=noisy.new_tensor(1.))
            finally: pool.end_chunk()
            if counts != compiler.backend_calls: raise RuntimeError('cached replay recompiled')
            if tuple(g.replay_count-v for g,v in zip(graphs,before)) != ((0,3,1,1) if cross else (1,3,0,1)):
                raise RuntimeError('cached replay counts changed')
            if any(g.capture_count != 1 for g in graphs): raise RuntimeError('cached graph recaptured')
            cursor.commit()
            slot['prefix_owner'] = (a['session'], index)
            a['next_chunk'] += 1
            return final
        except BaseException:
            self.failed = True
            raise

    def end_session(self, engine):
        # The prefix lease is acquired lazily at chunk 5, not at start.
        # An early stop may therefore see a retained but unleased cursor.
        a = self.active
        if a is None or a['engine'] is not engine or self.failed or self.closed:
            raise RuntimeError('no clean resident session to park')
        slot, session = a['slot'], a['session']
        cursor = slot.get('prefix_cursor')
        leased = slot['bound_session'] == session
        if cursor is not None:
            if cursor.closed or cursor.ordinal is not None:
                raise RuntimeError('incomplete/closed prefix session cannot park')
            if leased:
                if cursor.session != session or cursor.next_chunk != a['next_chunk']:
                    raise RuntimeError('stale prefix session cannot park')
            elif (cursor.session is not None or a['next_chunk'] != 5
                  or not 0 <= engine.index <= 5):
                raise RuntimeError('unbound prefix session advanced unexpectedly')
        elif leased or a['next_chunk'] != 5 or not 0 <= engine.index <= 5:
            raise RuntimeError('missing prefix cursor after steady work')
        # Validate before the base finalizer releases ownership/emits parked.
        super().end_session(engine)
        if leased:
            cursor.park(session)

    def _destroy_slot(self, slot):
        import torch
        extra = slot.get('prefix_extra', [])
        base.close_full_student_graphs(extra, synchronize=lambda:torch.cuda.synchronize(self.device), emit=self.emit)
        super()._destroy_slot(slot)
        slot.pop('prefix_bank', None)

    def report(self):
        report = super().report()
        report['selected_optimization'] = 'v11e-prefix-and-per-forward-geometry'
        report['prefix_shapes'] = {key:dict(reuse_captures=s['reuse_graph'].capture_count,
            refresh_route=s['refresh_route'],
            reuse_replays=s['reuse_graph'].replay_count,
            cached_bytes=sum(t.numel()*t.element_size() for ts in s['prefix_bank'].values.values() for t in ts))
            for key,s in self.slots.items() if 'reuse_graph' in s}
        return report
