"""Hand-written parameter EMA (no diffusers). fp32 shadow for fp16/bf16 training."""
import torch


class EMA:
    def __init__(self, model, decay=0.9999, warmup=True):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        self.shadow = {k: p.detach().clone().float()
                       for k, p in model.named_parameters() if p.requires_grad}
        self._backup = None

    def _cur_decay(self):
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model):
        d = self._cur_decay()
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1 - d)
        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, model):
        for k, p in model.named_parameters():
            if k in self.shadow:
                p.data.copy_(self.shadow[k].to(p.dtype))

    @torch.no_grad()
    def store(self, model):
        self._backup = {k: p.detach().clone() for k, p in model.named_parameters()}

    @torch.no_grad()
    def restore(self, model):
        for k, p in model.named_parameters():
            if self._backup is not None and k in self._backup:
                p.data.copy_(self._backup[k])
        self._backup = None

    def state_dict(self):
        return {"decay": self.decay, "warmup": self.warmup,
                "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        self.warmup = sd.get("warmup", True)
        self.num_updates = sd["num_updates"]
        self.shadow = {k: v.clone().float() for k, v in sd["shadow"].items()}
