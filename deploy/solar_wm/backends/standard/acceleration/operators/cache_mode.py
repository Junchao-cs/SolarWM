"""Prepare full BF16 modulation tables with the exact compiled timestep and projection paths."""
import ast
import copy
import torch
from .adaln import WIDTH, time_key


def embedding_plan(unit, calls):
    body, = [n.body for n in ast.walk(unit) if isinstance(n,ast.With)
             and any(isinstance(s,ast.Expr) and s.value is calls[0] for s in n.body)]
    first = next(i for i,s in enumerate(body) if isinstance(s,ast.Expr) and s.value is calls[0])
    op=calls[0]
    projection_input=op.args[1].id
    block=body[first-25:first-1]
    assert len(block)==24 and isinstance(block[0],ast.Assign)
    assert ast.unparse(block[0].value.func)=='empty_strided_cuda'
    callee=lambda s:ast.unparse(s.value.func) if isinstance(s,ast.Expr) and isinstance(s.value,ast.Call) else ''
    kernels=[callee(s) for s in block if isinstance(s,ast.Expr)]
    assert len(kernels)==6 and kernels[2]==kernels[4]=='extern_kernels.mm'
    assert all(term in kernels[i] for i,term in [(0,'arange_cat_cos_div_exp_mul_sin'),(1,'cat_slice'),(3,'addmm_silu'),(5,'to_copy_addmm_silu')])
    assert block[-1].value.args[2].id==projection_input
    args=[block[2].value.args[0].id,block[9].value.args[1].args[0].id,
          block[15].value.args[1].id,block[18].value.args[1].args[0].id,
          block[-1].value.args[0].id]
    assert len(set(args))==5
    assert set(args)=={n.id for s in block for n in ast.walk(s) if isinstance(n,ast.Name) and n.id.startswith('arg')}
    helper=ast.parse('def _compute_embedding('+','.join(args)+'):\n    pass').body[0]
    helper.body=copy.deepcopy(block)+[ast.Return(ast.Name(projection_input,ast.Load()))]
    tree=ast.fix_missing_locations(ast.Module(body=[helper],type_ignores=[]))
    capture=ast.Expr(ast.Call(ast.Name('_adaln_register_embed',ast.Load()),
                              [ast.Name(n,ast.Load()) for n in args[1:]],[]))
    body.insert(first-25,ast.copy_location(capture,block[0]))
    return tree


class Cache:
    def __init__(self,root,rank):
        self.root,self.rank=root,rank
        self.buffers={}
        self.tables={}
        self.embeddings={}
        self.weights={}
        self.time_weights={}
        self.helpers={}
        self.times={}
        self.keys=[]
        self.session=None
        self.context=None
        self.initialized=set()
        self.checked=set()

    def make_embedding(self,phase,key):
        if key not in self.embeddings:
            self.embeddings[key]=self.helpers[phase](self.times[key],*self.time_weights[phase])
        return self.embeddings[key]

    def prepare(self,unit,calls,phase,module):
        tree=embedding_plan(unit,calls)
        ns=dict(vars(module))
        exec(compile(tree,'<original-compiled-timestep>','exec'),ns)
        self.helpers[phase]=ns['_compute_embedding']
        def register(*weights):
            if phase not in self.time_weights:
                assert not torch.cuda.is_current_stream_capturing()
                self.time_weights[phase]=weights
        # geometry takes its execution namespace before it compiles the rewritten AST.
        # The callable itself is installed in bind_module before the namespace is copied.
        self.registrars[phase]=register

    def register_module(self,phase,module):
        if not hasattr(self,'registrars'):self.registrars={}
        def register(*args):self.registrars[phase](*args)
        module._adaln_register_embed=register

    def build_layer(self,phase,layer):
        mm,bias,weight=self.weights[phase,layer]
        for key in dict.fromkeys(self.keys):
            if not key.startswith(phase+'-') or (key,layer) in self.initialized:continue
            assert not torch.cuda.is_current_stream_capturing()
            emb=self.make_embedding(phase,key)
            if key not in self.tables:
                self.tables[key]=emb.new_empty((50,len(emb),WIDTH))
            mm(bias,emb,weight,alpha=1,beta=1,out=self.tables[key][layer])
            self.initialized.add((key,layer))

    def enter(self,engine,slot):
        if self.session==engine.session_count:return
        from solar.backends.minimax_h3.torch_layout import build_row_timesteps
        self.session=engine.session_count
        inputs=engine.inputs
        steps=list(engine.schedule.timesteps)
        assert len(steps)==4
        steps.append(steps[0].new_tensor(1.))
        self.keys=[]
        for i,step in enumerate(steps):
            phase='refresh' if i==4 else 'denoise'
            times,_=build_row_timesteps(inputs.layout('rollout'),step,inputs.audio_timestep,
                                        text_timestep=1.,condition_video_timestep=inputs.keyframe_timestep,device=engine.device)
            key=time_key(phase,times)
            self.keys.append(key)
            self.times[key]=times
        for phase,layer in self.weights:self.build_layer(phase,layer)
        for (phase,mode),buf in self.buffers.items():
            buf.copy_(self.tables[self.keys[4 if phase=='refresh' else 0]])

    def bind_function(self,phase,bank):
        def cached(layer,mm,bias,inp,weight,*,alpha,beta,out):
            assert alpha==beta==1
            mode=bank.mode if phase=='denoise' else 'refresh'
            tag=(phase,mode)
            if (phase,layer) not in self.weights:
                assert not torch.cuda.is_current_stream_capturing()
                self.weights[phase,layer]=(mm,bias,weight)
                self.build_layer(phase,layer)
            if tag not in self.buffers:
                assert not torch.cuda.is_current_stream_capturing()
                self.buffers[tag]=out.new_empty((50,*out.shape))
            if (tag,layer) not in self.checked:
                assert not torch.cuda.is_current_stream_capturing()
                key=self.keys[4 if phase=='refresh' else 0]
                assert torch.equal(inp.view(torch.uint8),self.make_embedding(phase,key).view(torch.uint8))
                self.buffers[tag][layer].copy_(self.tables[key][layer])
                self.checked.add((tag,layer))
            out.copy_(self.buffers[tag][layer])
            return out
        return cached

    def select(self,ordinal):
        engine,_ = self.context
        if ordinal == 0 and engine.index > 5:
            self.buffers['denoise','reuse'].copy_(self.tables[self.keys[0]])
        if ordinal in (1,2,3):
            self.buffers['denoise','reuse'].copy_(self.tables[self.keys[ordinal]])
