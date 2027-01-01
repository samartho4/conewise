"""Make the official MIB evaluation faster without changing what it computes.

    import faster_official_eval   # before anything uses transformer_lens

TransformerLens 2.15 has two places that multiply a large tensor by broadcasting and then sum over an
axis.  Both are the contraction that einsum does in one pass.  On two CPU cores, evaluating three GPT-2
circuits on 40 IOI prompts went from 92.9 seconds to 16.5, and every score agreed to about six digits.
Not measured on a GPU.  ``time_official.py`` beside this file is the measurement.
"""
import inspect, textwrap, torch
import transformer_lens.components.abstract_attention as A
import transformer_lens.components.grouped_query_attention as Q
import transformer_lens.utilities.attention as U
def complex_attn_linear(input, w, b):
    return torch.einsum('bphd,hde->bphe', input, w) + b
for mod in (A, Q, U): mod.complex_attn_linear = complex_attn_linear
src = textwrap.dedent(inspect.getsource(A.AbstractAttention.forward))
old = "unhooked_result = (z * w).sum(-2)"
assert src.count(old) == 1
src = src.replace(old, "unhooked_result = torch.einsum('bphe,hed->bphd', z[..., 0], w[0, 0])")
ns = {}; exec(compile(src, A.__file__, 'exec'), A.__dict__, ns)
A.AbstractAttention.forward = ns['forward']
