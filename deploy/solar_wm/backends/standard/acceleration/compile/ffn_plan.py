"""Specialize only the 50 Transformer-block FFNs in a compiled steady runner."""
import ast
from collections import Counter

VIDEO='torch.ops.aten._scaled_dot_product_cudnn_attention.default'
def checked(condition, detail):
    if not condition: raise RuntimeError('FFN plan mismatch: '+str(detail))

def op(call):
    return ast.unparse(call.func)

def weight(call):
    view=call.args[1]
    if not isinstance(view,ast.Call) or op(view)!='reinterpret_tensor': return None
    shape=view.args[1]
    if not isinstance(shape,ast.Tuple) or not all(isinstance(x,ast.Constant) and type(x.value)==int for x in shape.elts):return None
    return tuple(x.value for x in shape.elts),view.args[0]

def specialize(unit):
    calls=sorted([n for n in ast.walk(unit) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)],key=lambda n:n.lineno)
    videos=[c.lineno for c in calls if c.func.attr=='default' and op(c)==VIDEO]
    checked(len(videos)==50,('video count',len(videos)))
    gemms=[c for c in calls if c.func.attr=='mm' and op(c)=='extern_kernels.mm']
    tritons=[c for c in calls if c.func.attr=='run']
    matched=Counter()
    for i,lo in enumerate(videos):
        hi=videos[i+1] if i<49 else float('inf')
        layer=[(c,weight(c)) for c in gemms if lo<c.lineno<hi]
        byout={c.keywords[0].value.id:(c,w) for c,w in layer if w is not None and len(c.keywords)==1 and c.keywords[0].arg=='out'}
        for sub,ins,outs in [('up',5376,28672),('down',14336,5376)]:
            pairs=[]
            for c,w in layer:
                if not w or w[0]!=(384,outs) or not isinstance(c.args[0],ast.Name):continue
                first=byout.get(c.args[0].id)
                if first and first[1][0]==(ins,384):pairs.append((first[0],first[1][1],c,w[1]))
            checked(len(pairs)==1,(i,sub,'expected one pair',len(pairs)))
            a,wa,b,wb=pairs[0]
            out=b.keywords[0].value
            checked(isinstance(out,ast.Name),(i,sub,'out'))
            # Existing compiled allocations, argument layouts and all unrelated kernels remain live.
            a.func=ast.Name('_h3_ffn_validate',ast.Load());a.args=[ast.Constant(i),ast.Constant(sub),ast.Constant('A'),wa];a.keywords=[]
            b.func=ast.Name('_h3_ffn_skip_b',ast.Load());b.args=[ast.Constant(i),ast.Constant(sub),wb,ast.Name(out.id,ast.Load())];b.keywords=[]
            if i==49 and sub=='down':
                # The final output fans out to multiple epilogue readers. Initialize it once per graph.
                matched['last_clear']+=1
                continue
            reads=[c for c in tritons if b.lineno<c.lineno<hi and any(isinstance(x,ast.Name) and x.id==out.id for x in c.args)]
            checked(reads,(i,sub,'consumer'))
            consumer=reads[0];idx=1 if sub=='up' else 5
            checked(isinstance(consumer.args[idx],ast.Name) and consumer.args[idx].id==out.id,(i,sub,op(consumer),idx))
            expected='unsafe_view_add_mul_silu_split' if sub=='up' else 'unsafe_view_add_index_select_mul_slice_split_view'
            checked(expected in op(consumer),(i,sub,op(consumer)))
            consumer.args[idx]=ast.Call(ast.Name('_h3_ffn_zero',ast.Load()),[ast.Name(out.id,ast.Load())],[])
            matched[sub]+=1
    checked(matched=={'up':50,'down':49,'last_clear':1},matched)
    ast.fix_missing_locations(unit)
    return matched
