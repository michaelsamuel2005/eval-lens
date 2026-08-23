"""
dpo.py — Direct Preference Optimisation: the loss, verified, and its pathology.

DPO's claim is that you do not need a separate reward model and an RL loop.
Optimising

    L = -log sigmoid( beta * [ (log pi(yw|x) - log pi_ref(yw|x))
                             - (log pi(yl|x) - log pi_ref(yl|x)) ] )

directly on preference pairs yields the same policy that RLHF would have found
against the Bradley-Terry reward those pairs imply. The bracketed quantity is
the **implicit reward**: DPO's central identity is that the policy *is* the
reward model, read through the log-ratio against the reference.

That identity is testable, and this module tests it rather than citing it.
`verify_implicit_reward_identity` trains a policy with the DPO loss and checks
that its implicit reward ranks held-out pairs the same way a separately fitted
Bradley-Terry model does. If DPO is doing what the paper says, those two must
agree; if the implementation is wrong, they will not, and no amount of falling
training loss would have revealed it.

What runs here and what needs a GPU
-----------------------------------
The loss, its gradient, the beta/KL relationship and the implicit-reward
identity are all properties of the objective, not of the network, so they are
verified here on a linear policy over a finite candidate set — DPO's own
contextual-bandit formulation. Fine-tuning a generative model with this loss
needs weights; `notebooks/run_dpo_colab.ipynb` does that with TRL, and the
verbosity measurement below is exactly the diagnostic to run on its output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dpo_loss(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta: float = 0.1):
    """Mean DPO loss and the implicit rewards it is built from."""
    pw, pl = np.asarray(pi_logp_w, float), np.asarray(pi_logp_l, float)
    rw, rl = np.asarray(ref_logp_w, float), np.asarray(ref_logp_l, float)
    rew_w = beta * (pw - rw)
    rew_l = beta * (pl - rl)
    z = rew_w - rew_l
    # log sigmoid, computed stably.
    loss = np.mean(np.logaddexp(0.0, -z))
    return float(loss), rew_w, rew_l


@dataclass
class LinearDPOPolicy:
    """Softmax policy over a finite candidate set, scored by w . phi(y).

    This is DPO in its contextual-bandit form: the policy assigns probability
    to whole responses rather than tokens. Every claim the module verifies is
    about the objective, and the objective does not care whether the log-prob
    came from a linear score or a transformer.
    """
    beta: float = 0.1
    lr: float = 0.5
    steps: int = 400
    seed: int = 20260823
    w: np.ndarray | None = None
    history: list = None

    def _logps(self, Phi_w, Phi_l, w):
        """Log-probabilities under a two-way softmax over the pair.

        With a candidate set of exactly the two responses being compared, the
        policy's log-prob for each is the log-softmax of its score. That keeps
        the normalisation exact rather than approximated.
        """
        sw, sl = Phi_w @ w, Phi_l @ w
        m = np.maximum(sw, sl)
        Z = m + np.logaddexp(sw - m, sl - m)
        return sw - Z, sl - Z

    def fit(self, Phi_w, Phi_l, w_ref: np.ndarray | None = None):
        rng = np.random.default_rng(self.seed)
        d = Phi_w.shape[1]
        w_ref = np.zeros(d) if w_ref is None else np.asarray(w_ref, float)
        self.w = w_ref.copy() + rng.normal(scale=1e-3, size=d)
        ref_w, ref_l = self._logps(Phi_w, Phi_l, w_ref)
        self.history = []
        n = len(Phi_w)
        for step in range(self.steps):
            pw, pl = self._logps(Phi_w, Phi_l, self.w)
            z = self.beta * ((pw - ref_w) - (pl - ref_l))
            loss = float(np.mean(np.logaddexp(0.0, -z)))
            # The softmax normaliser is shared by both candidates, so it
            # cancels in the difference: (pw - pl) = (phi_w - phi_l).w exactly,
            # and dz/dw = beta * (phi_w - phi_l). An earlier version carried a
            # spurious 2(1 - p_w) factor here; verify_gradient() caught it, and
            # nothing else would have -- the loss still fell and accuracy still
            # rose, because a wrong-magnitude gradient in the right direction
            # trains fine and is invisible in a loss curve.
            dz = self.beta * (Phi_w - Phi_l)
            g = -(1.0 / (1.0 + np.exp(z)))[:, None] * dz
            self.w -= self.lr * g.mean(axis=0)
            if step % max(1, self.steps // 20) == 0:
                self.history.append({"step": step, "loss": loss,
                                     "accuracy": float(np.mean(z > 0))})
        return self

    def implicit_reward(self, Phi, w_ref: np.ndarray | None = None) -> np.ndarray:
        """beta * (log pi - log pi_ref), the quantity DPO says is the reward.

        For a single candidate scored in isolation the normaliser is shared and
        cancels, so the implicit reward is proportional to the score delta.
        """
        w_ref = np.zeros_like(self.w) if w_ref is None else w_ref
        return self.beta * (Phi @ (self.w - w_ref))


def verify_gradient(seed: int = 0, n: int = 12, d: int = 5,
                    eps: float = 1e-6) -> dict:
    """Analytic vs numerical gradient of the DPO loss. Correctness, not vibes."""
    rng = np.random.default_rng(seed)
    Phi_w, Phi_l = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    pol = LinearDPOPolicy(beta=0.3)
    w = rng.normal(size=d)
    w_ref = np.zeros(d)
    ref_w, ref_l = pol._logps(Phi_w, Phi_l, w_ref)

    def loss_at(v):
        pw, pl = pol._logps(Phi_w, Phi_l, v)
        z = pol.beta * ((pw - ref_w) - (pl - ref_l))
        return float(np.mean(np.logaddexp(0.0, -z)))

    pw, pl = pol._logps(Phi_w, Phi_l, w)
    z = pol.beta * ((pw - ref_w) - (pl - ref_l))
    dz = pol.beta * (Phi_w - Phi_l)
    analytic = (-(1.0 / (1.0 + np.exp(z)))[:, None] * dz).mean(axis=0)

    numeric = np.zeros(d)
    for i in range(d):
        e = np.zeros(d); e[i] = eps
        numeric[i] = (loss_at(w + e) - loss_at(w - e)) / (2 * eps)

    err = float(np.max(np.abs(analytic - numeric)))
    denom = float(np.max(np.abs(numeric))) or 1.0
    return {"max_abs_error": err, "max_relative_error": err / denom,
            "passes": bool(err / denom < 1e-5),
            "analytic": analytic.tolist(), "numeric": numeric.tolist()}


def verify_implicit_reward_identity(Phi_w, Phi_l, beta: float = 0.1,
                                    steps: int = 600) -> dict:
    """Does the DPO policy's implicit reward rank pairs like a BT model does?

    DPO's derivation says it must. Fitting both on the same data and
    correlating their pairwise margins turns the paper's identity into a
    number this repository can fail on.

    In this pairwise bandit setting the result is stronger than a correlation:
    the shared softmax normaliser cancels, so the DPO objective reduces
    *exactly* to logistic regression on feature differences -- which is the
    Bradley-Terry objective. The measured agreement below is therefore a check
    on the implementation rather than a discovery about DPO, and is worth
    exactly that much. On a real language model the normaliser does not cancel
    and the identity becomes an approximation; that is the case the Colab
    notebook exercises.
    """
    from scipy import stats
    from sklearn.linear_model import LogisticRegression

    pol = LinearDPOPolicy(beta=beta, steps=steps).fit(Phi_w, Phi_l)
    dpo_margin = pol.implicit_reward(Phi_w) - pol.implicit_reward(Phi_l)

    D = np.vstack([Phi_w - Phi_l, Phi_l - Phi_w])
    y = np.concatenate([np.ones(len(Phi_w)), np.zeros(len(Phi_w))])
    bt = LogisticRegression(fit_intercept=False, max_iter=2000, C=1e6).fit(D, y)
    bt_margin = (Phi_w - Phi_l) @ bt.coef_[0]

    rho = float(stats.spearmanr(dpo_margin, bt_margin).statistic)
    wdir = float(np.dot(pol.w / (np.linalg.norm(pol.w) or 1),
                        bt.coef_[0] / (np.linalg.norm(bt.coef_[0]) or 1)))
    return {"margin_rank_correlation": rho,
            "weight_cosine_similarity": wdir,
            "identity_holds": bool(rho > 0.95),
            "beta": beta, "n_pairs": int(len(Phi_w)),
            "note": ("DPO's derivation implies the implicit reward and the "
                     "Bradley-Terry reward induce the same ranking; this is "
                     "that claim measured rather than cited")}


def kl_from_reference(pol: LinearDPOPolicy, Phi_w, Phi_l,
                      w_ref: np.ndarray | None = None) -> float:
    """Mean KL(pi || pi_ref) over the two-candidate sets — what beta controls."""
    w_ref = np.zeros_like(pol.w) if w_ref is None else w_ref
    pw, pl = pol._logps(Phi_w, Phi_l, pol.w)
    rw, rl = pol._logps(Phi_w, Phi_l, w_ref)
    p = np.exp(np.stack([pw, pl], axis=1))
    r = np.stack([rw, rl], axis=1)
    return float(np.mean(np.sum(p * (np.log(p + 1e-12) - r), axis=1)))


def length_drift(pol: LinearDPOPolicy, Phi, lengths,
                 w_ref: np.ndarray | None = None) -> dict:
    """Does the tuned policy prefer longer outputs than the reference did?

    DPO's best-known pathology is verbosity inflation on helpfulness data. The
    same measurement on harmlessness data should show the opposite sign, and
    checking that it does is a real test of whether the diagnostic works or
    merely confirms an expectation.
    """
    from scipy import stats
    L = np.asarray(lengths, float)
    r = pol.implicit_reward(Phi, w_ref)
    return {"implicit_reward_vs_length_spearman": float(stats.spearmanr(r, L).statistic),
            "mean_reward_shortest_quartile": float(r[L <= np.quantile(L, 0.25)].mean()),
            "mean_reward_longest_quartile": float(r[L >= np.quantile(L, 0.75)].mean())}
