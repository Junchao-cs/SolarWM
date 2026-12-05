"""Apply the release's dependency-checked QKV schedule to the refresh wrapper as well."""
import ast
import json
from types import FunctionType
from pathlib import Path
from ..compile import geometry as geometry
from deploy.solar_wm.backends.standard.acceleration.operators import schedule

class ParsedRunner:
    def __init__(self, source, runner):
        self.source=source
        self.runner=runner
    def parse(self,source,*args,**kw):
        if source==self.source:
            return ast.Module(body=[self.runner],type_ignores=[])
        return ast.parse(source,*args,**kw)
    def __getattr__(self,key):
        return getattr(ast,key)

def transform(previous,method,module,bank,phase,directory,operators):
    if phase!='refresh':
        return previous(method,module,bank,phase,directory,operators)
    original=geometry.old.plan
    def plan(source):
        runner,receipt=schedule.transform(source)
        assert receipt['layers']==50 and receipt['moved_gemms']==300 and receipt['moved_collectives']==100
        assert receipt['collectives_unchanged']==200 and receipt['waits_unchanged']==202 and receipt['kernel_math_unchanged']
        globals_=dict(original.__globals__,ast=ParsedRunner(source,runner))
        use_scheduled=FunctionType(original.__code__,globals_,original.__name__,original.__defaults__,original.__closure__)
        out=use_scheduled(source)
        p=Path(directory)/'refresh-overlap-receipt.json'
        p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(receipt))
        print(f'REFRESH_OVERLAP rank={operators.rank} moved_gemms=300',flush=True)
        return out
    geometry.old.plan=plan
    try:return previous(method,module,bank,phase,directory,operators)
    finally:geometry.old.plan=original
