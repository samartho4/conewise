"""Which parts of GPT-2 decide that the drink goes to Mary?  Takes a few seconds on a laptop CPU."""

import conewise as cw

m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean="When John and Mary went to the store, John gave a drink to",
    corrupt="When John and Mary went to the store, Mary gave a drink to",
    answer=" Mary",
    foil=" John",
)

# Copy the residual stream from the clean run into the corrupt run, one layer and position at a time.
residual = m.patch(pair, "resid_pre")
print(residual, "\n")
print(residual.plan.explain(), "\n")

# The same for the output of every attention head.
heads = m.patch(pair, "z")
print(heads)

# In a notebook, `heads` alone draws the heatmap.  Elsewhere:
with open("heads.html", "w") as f:
    f.write(heads.to_html())
