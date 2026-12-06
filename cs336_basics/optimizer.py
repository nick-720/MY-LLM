from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):
        defaults = {"lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["t"] = 0

                state["t"] += 1
                t = state["t"]
                alpha_t = lr * math.sqrt((1 - beta2**t)) / (1 - beta1**t)
                p.data -= (lr * weight_decay * p.data)
                grad = p.grad.data
                state["m"] = (beta1 * state["m"]) + grad*(1 - beta1)
                state["v"] = (beta2 * state["v"]) + grad**2 * (1 - beta2)
                p.data -= alpha_t * state["m"] / (torch.sqrt(state["v"]) + eps)

        return loss

def get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters): #step, max_learning rate, minimum learning rate, warmup iterations, cosine decay iterations
    if it < warmup_iters:
        warmup_rate = (it / warmup_iters) * max_learning_rate
        return warmup_rate
    elif warmup_iters <= it <= cosine_cycle_iters:
        cosine_annealing = min_learning_rate + 0.5 * (1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)) * (max_learning_rate - min_learning_rate)
        return cosine_annealing
    else:
        post_annealing = min_learning_rate
        return post_annealing