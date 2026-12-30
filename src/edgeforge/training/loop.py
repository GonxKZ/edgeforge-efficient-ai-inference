"""The only training loop: a variant and its control differ in the hooks and in nothing else."""

import hashlib
import math
import time
from collections.abc import Sequence

import torch
from torch import nn

from edgeforge.contracts.family import ModelFamily
from edgeforge.contracts.precision import DType
from edgeforge.contracts.training import Budget, TrainingHook, TrainingRecord

AUTOCAST = {DType.BF16: torch.bfloat16, DType.FP16: torch.float16}


def _rate(budget: Budget, step: int) -> float:
    if step < budget.warmup_steps:
        return (step + 1) / budget.warmup_steps
    if budget.schedule == "constant":
        return 1.0
    done = (step - budget.warmup_steps) / max(1, budget.steps - budget.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * done))


def _optimizer(module: nn.Module, budget: Budget) -> torch.optim.Optimizer:
    chosen = [p for p in module.parameters() if p.requires_grad]
    if budget.optimizer == "sgd":
        return torch.optim.SGD(chosen, budget.learning_rate, momentum=0.9, weight_decay=budget.weight_decay)
    return torch.optim.AdamW(chosen, budget.learning_rate, weight_decay=budget.weight_decay)


def fit(
    family: ModelFamily,
    module: nn.Module,
    budget: Budget,
    *,
    seed: int,
    device: str,
    hooks: Sequence[TrainingHook] = (),
) -> TrainingRecord:
    torch.manual_seed(seed)
    network = family.network()
    module.to(device).train()
    started = time.time()
    for hook in hooks:
        hook.on_start(module, budget)
    optimizer = _optimizer(module, budget)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _rate(budget, step))
    scaler = torch.amp.GradScaler(device, enabled=budget.autocast is DType.FP16)
    order, curve = hashlib.sha256(), list[tuple[int, float]]()
    batches = network.training_batches(budget.batch_size, seed=seed, device=device)
    for step, batch in zip(range(budget.steps), batches, strict=False):
        order.update(batch.target.cpu().numpy().tobytes())
        with torch.autocast(device, dtype=AUTOCAST.get(budget.autocast), enabled=budget.autocast in AUTOCAST):
            answer: torch.Tensor | tuple[torch.Tensor, ...] = module(*batch.inputs)
            outputs = answer if isinstance(answer, tuple) else (answer,)
            loss = network.loss(outputs, batch)
            for hook in hooks:
                loss = hook.loss(outputs, batch, loss)
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(scaler.scale(loss))
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        for hook in hooks:
            hook.after_step(module, step)
        if step % max(1, budget.steps // 20) == 0 or step == budget.steps - 1:
            curve.append((step, float(loss.detach())))
            if not math.isfinite(curve[-1][1]):
                raise FloatingPointError(f"the training diverged: the loss of step {step} is not a finite number")
    return TrainingRecord(
        budget=budget,
        seed=seed,
        device=device,
        parameters=sum(p.numel() for p in module.parameters()),
        examples_seen=budget.steps * budget.batch_size,
        data_order_sha256=order.hexdigest(),
        loss_curve=tuple(curve),
        duration_s=round(time.time() - started, 3),
    )
