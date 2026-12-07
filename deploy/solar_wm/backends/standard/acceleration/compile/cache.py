"""Rebuild compiler metadata using source-bound cached kernels, without autotuning."""

from contextlib import contextmanager


class MetadataRebuildBudget:
    def __init__(self,maximum):self.maximum=maximum;self.calls=0
    @contextmanager
    def scope(self,module,emit):
        import torch._inductor.config as config
        if config.unsafe_skip_cache_dynamic_shape_guards:
            raise RuntimeError('unsafe cache guard bypass prohibited')
        original=module.fx_codegen_and_compile
        def rebuild(*args,**kwargs):
            if self.calls>=self.maximum:raise RuntimeError('metadata rebuild budget exhausted')
            self.calls+=1
            emit('fresh_cache_metadata_lowering',ordinal=self.calls,maximum=self.maximum)
            return original(*args,**kwargs)
        module.fx_codegen_and_compile=rebuild
        try:
            with config.patch(compile_threads=1):yield
        finally:
            altered=module.fx_codegen_and_compile is not rebuild
            module.fx_codegen_and_compile=original
            if altered:raise RuntimeError('metadata rebuild ownership changed')
