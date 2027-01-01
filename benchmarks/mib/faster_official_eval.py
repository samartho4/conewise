"""Speed-only patch for TransformerLens 2.15 on CPU: two broadcast-multiply-then-sum contractions
are replaced by the identical einsum. No change to semantics; checked by check_tl_fast.py."""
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
