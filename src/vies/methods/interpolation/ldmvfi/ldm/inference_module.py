"""Minimal module base for the published inference graph."""
import torch
class InferenceModule(torch.nn.Module):
    @property
    def device(self):
        return next(self.parameters()).device
