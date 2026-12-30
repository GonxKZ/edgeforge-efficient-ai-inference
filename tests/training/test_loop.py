"""One loop: what it promises to a technique and to its control."""

from dataclasses import replace
from math import inf

import pytest
import torch
from torch import nn

from edgeforge.contracts.precision import DType
from edgeforge.contracts.training import Budget, TorchBatch
from edgeforge.registry import family
from edgeforge.training.loop import fit

BUDGET = Budget(steps=4, batch_size=8, learning_rate=0.01, autocast=DType.FP32)


class Witness:
    """A hook that writes down when it is called and, if it is asked to, makes the loss infinite in one step."""

    def __init__(self, *, breaks: int | None = None) -> None:
        self.calls: list[str] = []
        self.breaks = breaks

    def on_start(self, module: nn.Module, budget: Budget) -> None:
        self.calls.append("start")

    def loss(self, outputs: tuple[torch.Tensor, ...], batch: TorchBatch, task_loss: torch.Tensor) -> torch.Tensor:
        self.calls.append("loss")
        return task_loss * inf if self.calls.count("loss") - 1 == self.breaks else task_loss

    def after_step(self, module: nn.Module, step: int) -> None:
        self.calls.append(f"after {step}")


def trained(budget: Budget = BUDGET, *, seed: int = 0, hooks: tuple[Witness, ...] = ()) -> tuple[nn.Module, str]:
    synthetic = family("synthetic")
    module = synthetic.network().build("tiny", seed=0)
    record = fit(synthetic, module, budget, seed=seed, device="cpu", hooks=hooks)
    assert record.examples_seen == budget.steps * budget.batch_size
    assert [step for step, _ in record.loss_curve] == list(range(budget.steps))
    return module, record.data_order_sha256


def test_the_same_seed_gives_the_same_network_and_the_same_order() -> None:
    (one, order), (other, again) = trained(), trained()
    assert order == again
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), other.parameters(), strict=True))
    assert trained(seed=1)[1] != order


def test_a_hook_changes_nothing_but_what_it_touches() -> None:
    """A variant and its control see the same data in the same order."""
    witness = Witness()
    module, order = trained(hooks=(witness,))
    plain, expected = trained()
    assert order == expected
    assert all(torch.equal(a, b) for a, b in zip(module.parameters(), plain.parameters(), strict=True))
    assert witness.calls == ["start", *(call for step in range(4) for call in ("loss", f"after {step}"))]


def test_frozen_weights_stay_as_they_were() -> None:
    synthetic = family("synthetic")
    module = synthetic.network().build("tiny", seed=0)
    frozen = module.get_parameter("head.weight").requires_grad_(False)
    before = frozen.detach().clone()
    fit(synthetic, module, BUDGET, seed=0, device="cpu")
    assert torch.equal(frozen, before)


def test_a_training_that_diverges_does_not_leave_a_network() -> None:
    with pytest.raises(FloatingPointError, match="diverged"):
        trained(replace(BUDGET, learning_rate=1e30))


def test_a_long_training_writes_down_some_steps_and_always_the_last_one() -> None:
    synthetic, budget = family("synthetic"), replace(BUDGET, steps=42)
    module = synthetic.network().build("tiny", seed=0)
    record = fit(synthetic, module, budget, seed=0, device="cpu")
    assert [step for step, _ in record.loss_curve] == [*range(0, 42, 2), 41]
    with pytest.raises(FloatingPointError, match="the loss of step 41"):
        fit(synthetic, module, budget, seed=0, device="cpu", hooks=(Witness(breaks=41),))


@pytest.mark.parametrize(
    "change",
    [{"optimizer": "sgd"}, {"schedule": "constant"}, {"warmup_steps": 2}, {"autocast": DType.BF16}, {"steps": 0}],
    ids=str,
)
def test_every_kind_of_budget_runs(change: dict[str, object]) -> None:
    module, _ = trained(replace(BUDGET, **change))
    assert all(torch.isfinite(weight).all() for weight in module.parameters())
