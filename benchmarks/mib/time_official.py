"""How long does the official evaluation take with and without the one-line change? GPT-2, IOI, circuits at two sizes."""
import sys, time, torch
from functools import partial
sys.path.insert(0,'/home/claude/ext/hannamw_MIB-circuit-track'); sys.path.insert(0,'/home/claude/work')
if sys.argv[1]=='fast': import tl_fast
from transformer_lens import HookedTransformer
from eap.graph import Graph
from eap.evaluate import evaluate_baseline, evaluate_graph
from MIB_circuit_track.metrics import get_metric
from MIB_circuit_track.utils import TASKS_TO_HF_NAMES, MODEL_NAME_TO_FULLNAME
from MIB_circuit_track.dataset import HFEAPDataset
torch.set_num_threads(2)
model=HookedTransformer.from_pretrained(MODEL_NAME_TO_FULLNAME['gpt2'],device='cpu')
model.cfg.use_split_qkv_input=True; model.cfg.use_attn_result=True; model.cfg.use_hook_mlp_in=True; model.cfg.ungroup_grouped_query_attention=True
ds=HFEAPDataset('mib-bench/ioi',model.tokenizer,split='test',task='ioi',model_name='gpt2'); ds.head(40)
dl=ds.to_dataloader(batch_size=20); metric=partial(get_metric('logit_diff','ioi',model.tokenizer,model),mean=False,loss=False)
g=Graph.from_model(model); torch.manual_seed(0)
g.apply_topn(0,True); evaluate_graph(model,g,dl,metric,quiet=True)
t=time.time(); out=[]
for k in (64,3249,16245):
    m=torch.zeros_like(g.real_edge_mask); idx=g.real_edge_mask.nonzero(); sel=idx[torch.randperm(len(idx))[:k]]; m[sel[:,0],sel[:,1]]=True
    g.reset(); g.in_graph[:]=m; g.nodes_in_graph[:]=True; g.prune(); out.append(evaluate_graph(model,g,dl,metric,quiet=True).mean().item())
print(sys.argv[1], round(time.time()-t,2),'s', [round(x,6) for x in out])
