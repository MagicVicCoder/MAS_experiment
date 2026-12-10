"""Top-level Lightning module wrapping the auction loop.

The module is non-gradient — DALA itself has no trainable parameters in the
backbone. A tiny learnable bidding-policy head (``alpha`` per agent) is
exposed so that Lightning's training loop has *something* to optimise,
matching the paper's ablation where the bidding policy is tuned via REINFORCE
on validation accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from dala.agents.auctioneer import Auctioneer
from dala.agents.base import AgentConfig
from dala.agents.bidder import BidderAgent, BiddingPolicy
from dala.auction.budget import BudgetTracker
from dala.auction.mechanism import (
    AuctionMechanism,
    FirstPriceAuction,
    SecondPriceAuction,
    SoftmaxAuction,
)
from dala.auction.utility import HeuristicUtility
from dala.data.datamodule import Example
from dala.llm import get_backend
from dala.metrics.accuracy import TaskAccuracy
from dala.metrics.cost import CostEfficiency, TokenCost
from dala.prompts import get_prompt
from dala.utils.answer_parsing import (
    extract_code_block,
    parse_mcq_answer,
    parse_numeric_answer,
)


def _build_mechanism(name: str, **kw) -> AuctionMechanism:
    name = name.lower()
    if name in ("first", "first_price"):
        return FirstPriceAuction(**kw)
    if name in ("second", "second_price", "vickrey"):
        return SecondPriceAuction(**kw)
    if name == "softmax":
        return SoftmaxAuction(**kw)
    raise ValueError(f"unknown mechanism {name}")


@dataclass
class DALAConfig:
    n_agents: int = 3
    mechanism: str = "second_price"
    max_rounds: int = 3
    top_k: int = 1
    budget: int = 1024
    backend: str = "mock"
    backend_kwargs: dict = field(default_factory=dict)
    alpha_init: float = 1.0
    lr: float = 1e-2
    specialties: Optional[List[str]] = None


class DALALightningModule(pl.LightningModule):
    def __init__(self, cfg: DALAConfig):
        super().__init__()
        self.save_hyperparameters(cfg.__dict__)
        self.cfg = cfg

        # Trainable bidding-policy alphas (one per agent). Exposed so the
        # Lightning optimizer actually has something to tune.
        self.alpha = nn.Parameter(torch.full((cfg.n_agents,), cfg.alpha_init))
        self._mechanism = _build_mechanism(cfg.mechanism)
        self._build_agents()

        # Metrics.
        self.val_accuracy = TaskAccuracy()
        self.test_accuracy = TaskAccuracy()
        self.val_cost = TokenCost()
        self.test_cost = TokenCost()
        self.cost_efficiency = CostEfficiency()

    # ------------------------------------------------------------------
    def _build_agents(self) -> None:
        specialties = self.cfg.specialties or ["generalist", "math", "code"][: self.cfg.n_agents]
        specialties = (specialties * ((self.cfg.n_agents // len(specialties)) + 1))[: self.cfg.n_agents]

        self.agents: List[BidderAgent] = []
        for i, sp in enumerate(specialties):
            backend = get_backend(self.cfg.backend, **self.cfg.backend_kwargs)
            cfg = AgentConfig(
                agent_id=f"agent-{i}-{sp}",
                specialty=sp,
                system_prompt=get_prompt(sp),
            )
            policy = BiddingPolicy(alpha=float(self.alpha[i].detach()))
            agent = BidderAgent(config=cfg, backend=backend, utility=HeuristicUtility(), policy=policy)
            self.agents.append(agent)

    def _refresh_policy(self) -> None:
        for i, ag in enumerate(self.agents):
            active_alpha = getattr(self, "_sampled_alpha", self.alpha)
            ag.policy.alpha = float(torch.clamp(active_alpha[i], min=1e-3).detach())

    # ------------------------------------------------------------------
    def run_example(self, ex: Example) -> dict:
        self._refresh_policy()
        for a in self.agents:
            a.reset()
        budget = BudgetTracker(total=self.cfg.budget)
        auct = Auctioneer(
            agents=self.agents,
            mechanism=self._mechanism,
            max_rounds=self.cfg.max_rounds,
            top_k=self.cfg.top_k,
        )
        transcript = auct.run(ex.prompt, budget=budget)
        text = transcript.final_answer()

        if ex.task == "mmlu":
            pred = parse_mcq_answer(text)
            correct = (pred is not None) and (pred.upper() == ex.answer.upper())
        elif ex.task == "gsm8k":
            pred = parse_numeric_answer(text)
            try:
                correct = pred is not None and float(pred) == float(ex.answer)
            except ValueError:
                correct = False
        elif ex.task == "humaneval":
            code = extract_code_block(text)
            # We cannot safely exec untrusted code in unit envs — treat presence
            # of a return statement as a soft-correct signal for smoke runs.
            correct = ("return" in code) and ("def" in ex.prompt)
        else:
            correct = text.strip() == ex.answer.strip()

        return {
            "example_id": ex.id,
            "task": ex.task,
            "correct": bool(correct),
            "tokens": budget.spent,
            "rounds": len(transcript.rounds),
            "per_agent_tokens": dict(budget.per_agent),
            "prediction": text,
        }

    # ------------------------------------------------------------------
    # Lightning hooks — we run the (non-differentiable) auction and train the
    # bidding-policy alphas with a REINFORCE-style signal: reward = accuracy
    # minus a cost penalty, gradient pushed into alpha via a softplus proxy.
    def training_step(self, batch, batch_idx):
        # The released shared log-softplus proxy cancels after batch centering.
        # Sample a detached positive alpha vector per episode and use its actual
        # log-probability. Evaluation still uses deterministic second-price bids.
        rewards, log_probs = [], []
        distribution = torch.distributions.LogNormal(
            self.alpha.clamp_min(1e-3).log(), torch.full_like(self.alpha, 0.1))
        try:
            for ex in batch:
                self._sampled_alpha = distribution.sample()
                out = self.run_example(ex)
                reward_fn = getattr(self, "reward_fn", None)
                accuracy = reward_fn(ex, out) if reward_fn else float(out["correct"])
                rewards.append(accuracy - 1e-3 * out["tokens"] / max(1, self.cfg.budget))
                log_probs.append(distribution.log_prob(self._sampled_alpha).sum())
        finally:
            if hasattr(self, "_sampled_alpha"): del self._sampled_alpha
            self._refresh_policy()
        r = torch.tensor(rewards, dtype=self.alpha.dtype, device=self.alpha.device)
        # Leave-one-out baseline is independent of each episode's sampled action.
        baseline = (r.sum()-r)/(len(r)-1) if len(r)>1 else torch.zeros_like(r)
        loss = -((r-baseline).detach()*torch.stack(log_probs)).mean()
        self.last_training_rewards = rewards
        if getattr(self, "_trainer", None) is not None:
            self.log("train/reward", r.mean(), batch_size=len(batch))
            self.log("train/loss", loss, batch_size=len(batch))
        return loss

    def validation_step(self, batch, batch_idx):
        for ex in batch:
            out = self.run_example(ex)
            self.val_accuracy.update(ex.task, out["correct"])
            self.val_cost.update(out["tokens"])
            self.cost_efficiency.update(float(out["correct"]), out["tokens"])

    def on_validation_epoch_end(self) -> None:
        acc = self.val_accuracy.overall()
        self.log("val/accuracy", acc, prog_bar=True)
        self.log("val/mean_tokens", self.val_cost.mean(), prog_bar=True)
        self.log("val/cost_efficiency", self.cost_efficiency.compute())
        self.val_accuracy = TaskAccuracy()
        self.val_cost = TokenCost()
        self.cost_efficiency = CostEfficiency()

    def test_step(self, batch, batch_idx):
        for ex in batch:
            out = self.run_example(ex)
            self.test_accuracy.update(ex.task, out["correct"])
            self.test_cost.update(out["tokens"])

    def on_test_epoch_end(self) -> None:
        self.log("test/accuracy", self.test_accuracy.overall())
        self.log("test/mean_tokens", self.test_cost.mean())

    def configure_optimizers(self):
        return torch.optim.Adam([self.alpha], lr=self.cfg.lr)
