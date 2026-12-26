"""conewise: ``m.patch(pair, site)``, one call per sweep.

The first sweep on a model also runs ``m.verify()``, which compares a few replays with full forward passes.
It happens once per model, so it is done while the model is set up and its time is reported there.
"""

from __future__ import annotations

from itertools import groupby

import torch

import conewise as cw

from . import Contender


class Conewise(Contender):
    always_full = True

    def __init__(self, hf, tokenizer, data):
        super().__init__(hf, tokenizer, data)
        self.m = cw.Model(hf, tokenizer)
        self.mode = self.m.verify()

    def variants(self, batch_sizes):
        return {"m.patch": self.patch}

    def patch(self, work, clock):
        pair = self.m.pair(self.data.clean, self.data.corrupt, self.data.answer, self.data.foil)
        options = {"positions": "each"} if work.name == "z_pos" else {}
        if work.is_full:
            grid = self.m.patch(pair, work.site, **options)
            self.plan = grid.plan
            return grid.values.flatten(0, -2)
        # part of a sweep (only with --smoke): one call per layer
        parts = []
        for layer, rows in groupby(work.rows, key=lambda row: row[0]):
            if work.name == "z_pos":
                options["units"] = [head for _, head in rows]
            parts.append(self.m.patch(pair, work.site, layers=[layer], **options).values.flatten(0, -2))
        return torch.cat(parts)
