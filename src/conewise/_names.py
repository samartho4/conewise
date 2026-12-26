"""Names that the command line needs before anything heavy is imported."""

# Where a site lives inside a layer, in execution order.  ``resid_pre`` of layer ``n_layers`` is the
# input of the final norm.
SITES = ("resid_pre", "q", "k", "v", "pattern", "z", "attn_out", "mlp_act", "mlp_out")
HEAD_SITES = ("q", "k", "v", "pattern", "z")


class ToolError(Exception):
    """A request cannot be answered; the message says what to do instead."""
