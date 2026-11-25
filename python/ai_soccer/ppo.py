"""PPO: generalised advantage estimation and the clipped update."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import TrainingConfig
from .policy import ActorCritic
from .rollout import Rollout


def gae(rew, val, done, next_value, next_done, gamma: float, lam: float):
    """Advantages and returns `[T, N, P]`. `done[s]` `[T, N]` marks Matches
    that restarted just before step `s`; a Match ending cuts every one of its
    Players' trajectories. `next_value`/`next_done` describe the step after
    the last one, for bootstrapping."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(rew[0])
    for s in reversed(range(T)):
        if s == T - 1:
            nonterminal, nv = 1.0 - next_done, next_value
        else:
            nonterminal, nv = 1.0 - done[s + 1], val[s + 1]
        nonterminal = nonterminal[:, None]
        delta = rew[s] + gamma * nv * nonterminal - val[s]
        last = delta + gamma * lam * nonterminal * last
        adv[s] = last
    return adv, adv + val


@dataclass
class LossStats:
    """From the update's last minibatch, except where noted."""

    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clipfrac: float  # mean over all minibatches
    explained_variance: float  # of the learner samples' returns
    learner_samples: int
    mean_learner_reward: float


def ppo_update(net: ActorCritic, opt: torch.optim.Optimizer, rollout: Rollout, t: TrainingConfig) -> LossStats:
    """`t.update_epochs` epochs of clipped PPO over the learner's samples in
    `rollout`, in `t.minibatches` minibatches, stopping early once the
    approximate KL passes `t.target_kl` (0 = never)."""
    r = rollout
    with torch.no_grad():
        adv, ret = gae(r.rew, r.val, r.done, net.value(r.next_obs), r.next_done, t.gamma, t.gae_lambda)
    m = r.mask
    b_obs, b_act, b_logp = r.obs[m], r.act[m], r.logp[m]
    b_adv, b_ret, b_val = adv[m], ret[m], r.val[m]
    B = b_obs.shape[0]
    mb = max(1, B // t.minibatches)
    clipfracs = []
    for _ in range(t.update_epochs):
        perm = torch.randperm(B, device=b_obs.device)
        for start in range(0, B, mb):
            idx = perm[start : start + mb]
            new_logp, ent, new_v = net.evaluate(b_obs[idx], b_act[idx])
            logratio = new_logp - b_logp[idx]
            ratio = logratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs.append(((ratio - 1.0).abs() > t.clip_coef).float().mean().item())
            a_mb = b_adv[idx]
            a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
            pg_loss = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - t.clip_coef, 1 + t.clip_coef)).mean()
            if t.clip_vloss:
                v_clipped = b_val[idx] + (new_v - b_val[idx]).clamp(-t.clip_coef, t.clip_coef)
                v_loss = 0.5 * torch.max((new_v - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()
            else:
                v_loss = 0.5 * ((new_v - b_ret[idx]) ** 2).mean()
            ent_loss = ent.mean()
            loss = pg_loss - t.ent_coef * ent_loss + t.vf_coef * v_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), t.max_grad_norm)
            opt.step()
        if t.target_kl > 0 and approx_kl > t.target_kl:
            break

    var_y = b_ret.var()
    explained = float("nan") if var_y == 0 else (1 - (b_ret - b_val).var() / var_y).item()
    return LossStats(
        policy_loss=pg_loss.item(),
        value_loss=v_loss.item(),
        entropy=ent_loss.item(),
        approx_kl=approx_kl.item(),
        clipfrac=sum(clipfracs) / len(clipfracs),
        explained_variance=explained,
        learner_samples=B,
        mean_learner_reward=r.rew[m].mean().item(),
    )
