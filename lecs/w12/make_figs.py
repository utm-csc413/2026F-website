"""Generate the figures used in lec12.qmd.

Usage: python make_figs.py   (requires numpy and matplotlib)
Writes PNGs to imgs/ next to this script and prints numerical checks.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "imgs"
DPI = 200
BLUE, ORANGE, GREEN, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def gauss_pdf(z, mu, sigma):
    return np.exp(-0.5 * ((z - mu) / sigma) ** 2) / np.sqrt(2 * np.pi * sigma**2)


def log_gauss_pdf(z, mu, sigma):
    return -0.5 * np.log(2 * np.pi * sigma**2) - 0.5 * ((z - mu) / sigma) ** 2


def kl_gauss(mu1, s1, mu2, s2):
    return np.log(s2 / s1) + (s1**2 + (mu1 - mu2) ** 2) / (2 * s2**2) - 0.5


def logsumexp(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))


def kl_gaussians():
    mu1, s1, mu2, s2 = 0.0, 1.0, 1.5, 1.5
    z = np.linspace(-5, 7, 4001)
    dz = z[1] - z[0]
    p, q = gauss_pdf(z, mu1, s1), gauss_pdf(z, mu2, s2)
    integrand = p * (log_gauss_pdf(z, mu1, s1) - log_gauss_pdf(z, mu2, s2))
    closed = kl_gauss(mu1, s1, mu2, s2)
    numeric = np.sum(integrand) * dz
    print(f"KL(N(0,1)||N(1.5,1.5^2)): closed form {closed:.4f}, numerical {numeric:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(z, p, color=BLUE, lw=2.5, label=rf"$p=\mathcal{{N}}({mu1:g}, {s1:g}^2)$")
    ax.plot(z, q, color=ORANGE, lw=2.5, label=rf"$q=\mathcal{{N}}({mu2:g}, {s2:g}^2)$")
    ax.set_xlabel("$z$")
    ax.set_title("The two densities")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.fill_between(z, integrand, where=integrand >= 0, color=BLUE, alpha=0.35,
                    label=r"$p > q$: adds to KL")
    ax.fill_between(z, integrand, where=integrand < 0, color=RED, alpha=0.35,
                    label=r"$p < q$: subtracts")
    ax.plot(z, integrand, color="k", lw=1.5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("$z$")
    ax.set_title(r"Integrand $p(z)\log\frac{p(z)}{q(z)}$")
    ax.text(0.97, 0.95,
            f"area = $D_{{KL}}(p\\,||\\,q)$\nclosed form: {closed:.3f}\nnumerical: {numeric:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "kl_gaussians.png", dpi=DPI)
    plt.close(fig)


def elbo_gap():
    """Toy model: z ~ N(0, 1), x | z ~ N(z^2, 0.8^2), observed x = 2 (bimodal posterior)."""
    x_obs, noise = 2.0, 0.8
    z = np.linspace(-6, 6, 8001)
    dz = z[1] - z[0]
    log_joint = log_gauss_pdf(z, 0.0, 1.0) + log_gauss_pdf(x_obs, z**2, noise)
    log_px = logsumexp(log_joint) + np.log(dz)
    log_post = log_joint - log_px
    posterior = np.exp(log_post)

    def elbo(m, s):
        q = gauss_pdf(z, m, s)
        return np.sum(q * (log_joint - log_gauss_pdf(z, m, s))) * dz

    def kl_to_posterior(m, s):
        q = gauss_pdf(z, m, s)
        return np.sum(q * (log_gauss_pdf(z, m, s) - log_post)) * dz

    ms, ss = np.linspace(-2, 2, 161), np.linspace(0.05, 2, 157)
    grid = np.array([[elbo(m, s) for s in ss] for m in ms])
    i, j = np.unravel_index(np.argmax(grid), grid.shape)
    best = (ms[i], ss[j])

    qs = [
        ("the prior N(0, 1)", (0.0, 1.0), ORANGE),
        ("narrow, between modes", (0.0, 0.3), RED),
        ("best Gaussian", best, GREEN),
    ]
    print(f"Toy model: log p(x) = {log_px:.4f}; best Gaussian q: mean {best[0]:.3f}, std {best[1]:.3f}")
    rows = []
    for name, (m, s), color in qs:
        e, gap = elbo(m, s), kl_to_posterior(m, s)
        print(f"  q={name:22s} ELBO {e:8.4f}  KL {gap:7.4f}  ELBO+KL {e + gap:8.4f}")
        rows.append((name, m, s, color, e, gap))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.fill_between(z, posterior, color="gray", alpha=0.3)
    ax.plot(z, posterior, color="k", lw=2.5, label=r"true posterior $p(z\,|\,x)$")
    for name, m, s, color, _, _ in rows:
        ax.plot(z, gauss_pdf(z, m, s), color=color, lw=2, ls="--",
                label=rf"$q$: {name} ($\mu$={m:.2f}, $\sigma$={s:.2f})")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0, 2.3)
    ax.set_xlabel("$z$")
    ax.set_title("Posterior and three Gaussian approximations")
    ax.legend(frameon=False, fontsize=10, loc="upper left")

    ax = axes[1]
    base = min(r[4] for r in rows) - 0.6
    xs = np.arange(len(rows))
    for k, (name, _, _, color, e, gap) in enumerate(rows):
        ax.bar(k, e - base, bottom=base, color=color, alpha=0.75, width=0.6)
        ax.bar(k, gap, bottom=e, color="white", edgecolor=color, hatch="//", width=0.6)
        ax.text(k, e + gap / 2, f"KL\n{gap:.2f}", ha="center", va="center", fontsize=10)
        ax.text(k, e - 0.12, f"ELBO\n{e:.2f}", ha="center", va="top", fontsize=10, color="white",
                fontweight="bold")
    ax.axhline(log_px, color="k", ls="--", lw=1.5)
    ax.text(len(rows) - 0.5, log_px + 0.08, rf"$\log p(x)$ = {log_px:.2f}", ha="right", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(["the prior\nN(0, 1)", "narrow,\nbetween modes", "best\nGaussian"], fontsize=10)
    ax.set_ylim(base, log_px + 0.6)
    ax.set_title(r"$\log p(x)$ = ELBO + KL gap")
    fig.tight_layout()
    fig.savefig(OUT / "elbo_gap.png", dpi=DPI)
    plt.close(fig)


def grad_variance():
    """Single-sample estimators of d/dmu E_{z ~ N(mu, sigma^2)}[z^2]; the true value is 2 mu."""
    rng = np.random.default_rng(0)
    mu, sigma, n = 2.0, 1.0, 200_000
    eps = rng.standard_normal(n)
    z = mu + sigma * eps
    score = z**2 * (z - mu) / sigma**2
    reparam = 2 * z
    print(f"Gradient estimators (true value {2 * mu}):")
    print(f"  score function: mean {score.mean():.3f}, std {score.std():.3f}")
    print(f"  reparameterization: mean {reparam.mean():.3f}, std {reparam.std():.3f}")

    fig, ax = plt.subplots(figsize=(10, 4.4))
    bins = np.linspace(-6, 35, 165)
    ax.hist(score, bins=bins, density=True, color=RED, alpha=0.45,
            label=f"score function (REINFORCE): std = {score.std():.1f}")
    ax.hist(reparam, bins=bins, density=True, color=BLUE, alpha=0.6,
            label=f"reparameterization: std = {reparam.std():.1f}")
    ax.axvline(2 * mu, color="k", ls="--", lw=1.5, label=rf"true gradient $2\mu$ = {2 * mu:g}")
    ax.set_xlabel(rf"single-sample gradient estimate ($\mu = {mu:g}$, $\sigma = {sigma:g}$)")
    ax.set_ylabel("density")
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "grad_variance.png", dpi=DPI)
    plt.close(fig)


def kl_prior_landscape():
    mu = np.linspace(-3, 3, 401)
    sigma = np.linspace(0.05, 3, 400)
    M, S = np.meshgrid(mu, sigma)
    K = 0.5 * (M**2 + S**2 - 1 - np.log(S**2))
    print(f"KL landscape: min {K.min():.5f} at mu={M.flat[K.argmin()]:.3f}, sigma={S.flat[K.argmin()]:.3f}")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    levels = [0.05, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5]
    cf = ax.contourf(M, S, K, levels=[0] + levels + [K.max()], cmap="viridis_r", alpha=0.85)
    cs = ax.contour(M, S, K, levels=levels, colors="k", linewidths=0.7)
    ax.clabel(cs, fmt="%g", fontsize=9)
    ax.plot(0, 1, marker="*", color="white", markersize=18, markeredgecolor="k")
    ax.annotate(r"minimum: $\mu=0,\ \sigma=1$" "\n" r"($q$ = prior)", xy=(0, 1), xytext=(-1.0, 2.5),
                ha="center", arrowprops=dict(arrowstyle="->", color="k"), fontsize=12,
                bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    ax.set_xlabel(r"encoder mean $\mu$")
    ax.set_ylabel(r"encoder std $\sigma$")
    ax.set_title(r"$\frac{1}{2}(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$")
    cbar = fig.colorbar(cf, ax=ax, label="KL to $\\mathcal{N}(0, 1)$")
    cbar.set_ticks([0, 0.5, 1, 2, 3, 4, 5])
    cbar.set_ticklabels(["0", "0.5", "1", "2", "3", "4", "5"])
    fig.tight_layout()
    fig.savefig(OUT / "kl_prior_landscape.png", dpi=DPI)
    plt.close(fig)


PARAM_FC, RAND_FC, LOSS_FC, VAR_FC = "#dbe9f6", "#eeeeee", "#fde3c8", "#ffffff"


def _box(ax, xy, text, w, h, fc, round_=True, circle=False, fontsize=14):
    from matplotlib.patches import Circle, FancyBboxPatch

    x, y = xy
    if circle:
        patch = Circle((x, y), radius=w / 2, fc=fc, ec="k", lw=1.3)
    else:
        style = "round,pad=0.02,rounding_size=0.15" if round_ else "square,pad=0.02"
        patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style, fc=fc, ec="k", lw=1.3)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.4)
    return patch


def _arrow(ax, a, b, dashed=False, label=None, rad=0.0, label_xy=None, color="k"):
    ax.annotate("", xy=_box_center(b), xytext=_box_center(a),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color, patchA=a, patchB=b,
                                shrinkA=3, shrinkB=3, linestyle="--" if dashed else "-",
                                connectionstyle=f"arc3,rad={rad}", mutation_scale=18))
    if label:
        ax.text(*label_xy, label, ha="center", va="center", fontsize=12, color=color,
                bbox=dict(fc="white", ec="none", pad=1))


def _box_center(patch):
    if hasattr(patch, "center"):
        return patch.center
    return (patch.get_x() + patch.get_width() / 2, patch.get_y() + patch.get_height() / 2)


def diagram_generative():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    prior = _box(ax, (1.3, 1.8), "prior\n$p(z) = \\mathcal{N}(0, I)$", 2.2, 1.0, RAND_FC)
    z = _box(ax, (4.1, 1.8), "$z$\nlatent\nfeatures", 1.45, 1.45, VAR_FC, circle=True)
    dec = _box(ax, (7.0, 2.85), "generation\ndecoder $p_\\theta(x\\,|\\,z)$", 2.9, 1.0, PARAM_FC)
    x = _box(ax, (10.6, 1.8), "$x$\nimage", 1.3, 1.3, VAR_FC, circle=True)
    enc = _box(ax, (7.0, 0.75), "inference\nencoder $q_\\phi(z\\,|\\,x) \\approx p(z\\,|\\,x)$", 3.6, 1.0, PARAM_FC)
    _arrow(ax, prior, z, label="sample", label_xy=(2.95, 2.15))
    _arrow(ax, z, dec)
    _arrow(ax, dec, x)
    _arrow(ax, x, enc, dashed=True)
    _arrow(ax, enc, z, dashed=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "vae_generation_inference.png", dpi=DPI)
    plt.close(fig)


def diagram_vae_forward():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    x = _box(ax, (0.55, 2.3), "$x$", 0.8, 0.8, VAR_FC, circle=True)
    enc = _box(ax, (2.2, 2.3), "encoder\nweights $\\phi$", 1.7, 1.0, PARAM_FC)
    mu = _box(ax, (4.2, 3.0), "$\\mu$", 0.8, 0.65, VAR_FC, round_=False)
    sig = _box(ax, (4.2, 1.6), "$\\sigma$", 0.8, 0.65, VAR_FC, round_=False)
    eps = _box(ax, (6.6, 4.05), "$\\epsilon \\sim \\mathcal{N}(0, I)$\nrandom input, no gradient", 3.3, 0.9, RAND_FC)
    zz = _box(ax, (6.6, 2.3), "$z = \\mu + \\sigma \\odot \\epsilon$", 2.4, 0.75, VAR_FC, round_=False)
    dec = _box(ax, (9.2, 2.3), "decoder\nweights $\\theta$", 1.7, 1.0, PARAM_FC)
    xhat = _box(ax, (11.0, 2.3), "$\\hat{x}$", 0.8, 0.8, VAR_FC, circle=True)
    rec = _box(ax, (11.0, 4.0), "reconstruction term\n$\\log p_\\theta(x\\,|\\,z)$", 2.9, 0.95, LOSS_FC)
    kl = _box(ax, (6.6, 0.6), "KL term  $D_{KL}(q_\\phi(z\\,|\\,x)\\,||\\,\\mathcal{N}(0, I))$", 5.2, 0.75, LOSS_FC)
    _arrow(ax, x, enc)
    _arrow(ax, enc, mu)
    _arrow(ax, enc, sig)
    _arrow(ax, mu, zz)
    _arrow(ax, sig, zz)
    _arrow(ax, eps, zz)
    _arrow(ax, zz, dec)
    _arrow(ax, dec, xhat)
    _arrow(ax, xhat, rec, dashed=True, color="#b35900")
    _arrow(ax, mu, kl, dashed=True, color="#b35900")
    _arrow(ax, sig, kl, dashed=True, color="#b35900")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "vae_forward_pass.png", dpi=DPI)
    plt.close(fig)


def coin_kl_check():
    p, q = np.array([0.3, 0.7]), np.array([0.5, 0.5])
    print(f"Coin example: KL(q||p) = {np.sum(q * np.log(q / p)):.4f} nats, "
          f"KL(p||q) = {np.sum(p * np.log(p / q)):.4f} nats")


# ---------------------------------------------------------------------------
# Diffusion models
# ---------------------------------------------------------------------------

T_STEPS = 1000


def linear_betas(T=T_STEPS):
    return np.linspace(1e-4, 0.02, T)


def cosine_betas(T=T_STEPS, s=0.008):
    t = np.arange(T + 1)
    f = np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(1 - f[1:] / f[:-1], 0, 0.999)


def alpha_bars(betas):
    """alpha_bar[t] for t = 0..T, with alpha_bar[0] = 1."""
    return np.concatenate([[1.0], np.cumprod(1 - betas)])


BETAS = linear_betas()
ABAR = alpha_bars(BETAS)


class Mixture:
    """Isotropic Gaussian mixture in d dimensions; its noised marginals are mixtures too."""

    def __init__(self, weights, means, stds):
        self.w = np.asarray(weights, float)
        self.m = np.atleast_2d(np.asarray(means, float))
        self.s = np.asarray(stds, float)
        if self.m.shape[0] != len(self.w):
            self.m = self.m.T

    def sample(self, n, rng):
        k = rng.choice(len(self.w), size=n, p=self.w)
        return self.m[k] + self.s[k, None] * rng.standard_normal((n, self.m.shape[1])), k

    def _parts(self, x, ab):
        mu = np.sqrt(ab) * self.m
        v = ab * self.s**2 + (1 - ab)
        diff = x[:, None, :] - mu[None]
        d = x.shape[1]
        logp = np.log(self.w) - 0.5 * d * np.log(2 * np.pi * v) - 0.5 * np.sum(diff**2, -1) / v
        return diff, v, logp

    def log_density(self, x, ab):
        _, _, logp = self._parts(x, ab)
        mx = logp.max(1, keepdims=True)
        return (mx + np.log(np.exp(logp - mx).sum(1, keepdims=True)))[:, 0]

    def score(self, x, ab):
        diff, v, logp = self._parts(x, ab)
        r = np.exp(logp - logp.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        return -np.sum(r[..., None] * diff / v[None, :, None], axis=1)

    def eps_star(self, x, t):
        """Optimal noise prediction E[eps | x_t] = -sqrt(1 - abar_t) * score."""
        return -np.sqrt(1 - ABAR[t]) * self.score(x, ABAR[t])


def ddpm_sample(eps_fn, n, d, rng, keep_every=None):
    """DDPM ancestral sampling (Algorithm 2) with sigma_t^2 = beta_t."""
    x = rng.standard_normal((n, d))
    traj = [x.copy()] if keep_every else None
    for t in range(T_STEPS, 0, -1):
        b = BETAS[t - 1]
        mean = (x - b / np.sqrt(1 - ABAR[t]) * eps_fn(x, t)) / np.sqrt(1 - b)
        x = mean + (np.sqrt(b) * rng.standard_normal(x.shape) if t > 1 else 0)
        if keep_every and (t - 1) % keep_every == 0:
            traj.append(x.copy())
    return x, traj


DATA_1D = Mixture([0.35, 0.65], [[-1.5], [1.2]], [0.2, 0.3])


def ring_mixture(n=8, radius=1.5, std=0.12):
    ang = 2 * np.pi * np.arange(n) / n
    return Mixture(np.full(n, 1 / n), np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1),
                   np.full(n, std))


def diffusion_checks():
    rng = np.random.default_rng(0)
    print("Diffusion checks:")

    x0, t = 1.0, 500
    x = np.full(200_000, x0)
    for s in range(1, t + 1):
        x = np.sqrt(1 - BETAS[s - 1]) * x + np.sqrt(BETAS[s - 1]) * rng.standard_normal(x.shape)
    print(f"  q(x_t|x_0), t={t}: chain mean {x.mean():.4f} std {x.std():.4f} | "
          f"closed form mean {np.sqrt(ABAR[t]) * x0:.4f} std {np.sqrt(1 - ABAR[t]):.4f}")

    x0, xt, t = 0.7, 0.3, 200
    b, ab, ab_prev = BETAS[t - 1], ABAR[t], ABAR[t - 1]
    g = np.linspace(-3, 3, 200_001)
    logw = log_gauss_pdf(xt, np.sqrt(1 - b) * g, np.sqrt(b)) + \
        log_gauss_pdf(g, np.sqrt(ab_prev) * x0, np.sqrt(1 - ab_prev))
    w = np.exp(logw - logw.max())
    w /= w.sum()
    num_mean = np.sum(w * g)
    num_var = np.sum(w * (g - num_mean) ** 2)
    mu_tilde = np.sqrt(ab_prev) * b / (1 - ab) * x0 + np.sqrt(1 - b) * (1 - ab_prev) / (1 - ab) * xt
    beta_tilde = (1 - ab_prev) / (1 - ab) * b
    print(f"  posterior q(x_t-1|x_t,x_0): numerical mean {num_mean:.6f} var {num_var:.3e} | "
          f"formula mean {mu_tilde:.6f} var {beta_tilde:.3e}")

    eps = 0.37
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    mu_a = np.sqrt(ab_prev) * b / (1 - ab) * x0 + np.sqrt(1 - b) * (1 - ab_prev) / (1 - ab) * xt
    mu_b = (xt - b / np.sqrt(1 - ab) * eps) / np.sqrt(1 - b)
    print(f"  eps-rewrite of mu_tilde: {mu_a:.8f} vs {mu_b:.8f}")

    # ELBO decomposition with a small chain and an arbitrary Gaussian reverse model
    betas = np.linspace(0.05, 0.4, 5)
    abar = alpha_bars(betas)
    Tn, x0, n = len(betas), 0.8, 1_000_000
    a_r, c_r, sig = 0.9, 0.05, np.sqrt(betas)

    def log_p_rev(x_prev, x_cur, t):
        return log_gauss_pdf(x_prev, a_r * x_cur + c_r, sig[t - 1])

    xs = [np.full(n, x0)]
    for t in range(1, Tn + 1):
        xs.append(np.sqrt(1 - betas[t - 1]) * xs[-1] + np.sqrt(betas[t - 1]) * rng.standard_normal(n))
    direct = log_gauss_pdf(xs[Tn], 0, 1)
    for t in range(1, Tn + 1):
        direct = direct + log_p_rev(xs[t - 1], xs[t], t) - \
            log_gauss_pdf(xs[t], np.sqrt(1 - betas[t - 1]) * xs[t - 1], np.sqrt(betas[t - 1]))

    decomposed = -kl_gauss(np.sqrt(abar[Tn]) * x0, np.sqrt(1 - abar[Tn]), 0, 1)
    for t in range(2, Tn + 1):
        xt = np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * rng.standard_normal(n)
        b = betas[t - 1]
        mt = np.sqrt(abar[t - 1]) * b / (1 - abar[t]) * x0 + \
            np.sqrt(1 - b) * (1 - abar[t - 1]) / (1 - abar[t]) * xt
        st = np.sqrt((1 - abar[t - 1]) / (1 - abar[t]) * b)
        decomposed = decomposed - kl_gauss(mt, st, a_r * xt + c_r, sig[t - 1]).mean()
    x1 = np.sqrt(abar[1]) * x0 + np.sqrt(1 - abar[1]) * rng.standard_normal(n)
    decomposed = decomposed + log_p_rev(x0, x1, 1).mean()
    print(f"  ELBO: direct {direct.mean():.4f} (+/- {direct.std() / np.sqrt(n):.4f}) | "
          f"decomposed {decomposed:.4f}")

    t = 300
    x0s, _ = DATA_1D.sample(2_000_000, rng)
    eps = rng.standard_normal(x0s.shape)
    xts = np.sqrt(ABAR[t]) * x0s + np.sqrt(1 - ABAR[t]) * eps
    for target in (-1.0, 0.0, 0.8):
        sel = np.abs(xts[:, 0] - target) < 0.01
        formula = DATA_1D.eps_star(np.array([[target]]), t)[0, 0]
        print(f"  eps*(x_t={target:+.1f}, t={t}): Monte Carlo {eps[sel, 0].mean():.4f} | "
              f"from score {formula:.4f}")


def diffusion_forward_image():
    from matplotlib import cbook

    with cbook.get_sample_data("grace_hopper.jpg") as f:
        img = plt.imread(f, format="jpg")
    img = img[::4, ::4].astype(float) / 127.5 - 1
    eps = np.random.default_rng(1).standard_normal(img.shape)
    ts = [0, 100, 250, 500, 750, 1000]
    fig, axes = plt.subplots(1, len(ts), figsize=(13, 3.3))
    for ax, t in zip(axes, ts):
        xt = np.sqrt(ABAR[t]) * img + np.sqrt(1 - ABAR[t]) * eps
        ax.imshow(np.clip((xt + 1) / 2, 0, 1))
        ax.set_title(f"$t = {t}$\n" + rf"$\sqrt{{\bar\alpha_t}} = {np.sqrt(ABAR[t]):.2f}$", fontsize=13)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "diffusion_forward_image.png", dpi=DPI)
    plt.close(fig)


def diffusion_chain():
    rng = np.random.default_rng(2)
    ring = ring_mixture()
    pts, _ = ring.sample(600, rng)
    W, H = 12.0, 4.4
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y, r = 1.35, 0.5
    xs = {"x0": 1.0, "dots1": 3.0, "xtm1": 5.0, "xt": 7.2, "dots2": 9.2, "xT": 11.0}
    nodes = {
        "x0": _box(ax, (xs["x0"], y), "$x_0$", 2 * r, 0, VAR_FC, circle=True, fontsize=16),
        "xtm1": _box(ax, (xs["xtm1"], y), "$x_{t-1}$", 2 * r, 0, VAR_FC, circle=True, fontsize=16),
        "xt": _box(ax, (xs["xt"], y), "$x_t$", 2 * r, 0, VAR_FC, circle=True, fontsize=16),
        "xT": _box(ax, (xs["xT"], y), "$x_T$", 2 * r, 0, VAR_FC, circle=True, fontsize=16),
    }
    for k in ("dots1", "dots2"):
        ax.text(xs[k], y, r"$\cdots$", ha="center", va="center", fontsize=22)

    def arc(x_from, x_to, dashed, rad):
        ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k", mutation_scale=18,
                                    linestyle="--" if dashed else "-",
                                    connectionstyle=f"arc3,rad={rad}"))

    for a, b in (("x0", "dots1"), ("dots1", "xtm1"), ("xt", "dots2"), ("dots2", "xT")):
        pad_a = r + 0.08 if a.startswith("x") else 0.45
        pad_b = r + 0.08 if b.startswith("x") else 0.45
        arc(xs[a] + pad_a, xs[b] - pad_b, True, -0.45)
        arc(xs[b] - pad_b, xs[a] + pad_a, False, -0.45)
    _arrow(ax, nodes["xtm1"], nodes["xt"], dashed=True, rad=-0.5)
    _arrow(ax, nodes["xt"], nodes["xtm1"], rad=-0.5)
    ax.text((xs["xtm1"] + xs["xt"]) / 2, y + 0.95, r"$q(x_t\,|\,x_{t-1})$  (fixed noise)",
            ha="center", fontsize=13)
    ax.text((xs["xtm1"] + xs["xt"]) / 2, y - 1.05, r"$p_\theta(x_{t-1}\,|\,x_t)$  (learned)",
            ha="center", fontsize=13)

    for key, t, label in (("x0", 0, "data"), ("xt", 120, "partly noised"),
                          ("xT", T_STEPS, r"$\approx \mathcal{N}(0, I)$")):
        noised = np.sqrt(ABAR[t]) * pts + np.sqrt(1 - ABAR[t]) * rng.standard_normal(pts.shape)
        size = 1.35
        inset = fig.add_axes([(xs[key] - size / 2) / W, (y + 1.25) / H, size / W, size / H])
        inset.scatter(noised[:, 0], noised[:, 1], s=2, color=BLUE, alpha=0.6)
        inset.set_xlim(-3, 3)
        inset.set_ylim(-3, 3)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.spines[["top", "right"]].set_visible(True)
        inset.set_title(label, fontsize=11, pad=2)
    fig.savefig(OUT / "diffusion_chain.png", dpi=DPI)
    plt.close(fig)


def diffusion_schedules():
    t = np.arange(T_STEPS + 1)
    ab_cos = alpha_bars(cosine_betas())
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(t, np.sqrt(ABAR), color=BLUE, lw=2.5, label=r"linear: signal $\sqrt{\bar\alpha_t}$")
    ax.plot(t, np.sqrt(1 - ABAR), color=BLUE, lw=2.5, ls="--", label=r"linear: noise $\sqrt{1-\bar\alpha_t}$")
    ax.plot(t, np.sqrt(ab_cos), color=ORANGE, lw=2.5, label=r"cosine: signal $\sqrt{\bar\alpha_t}$")
    ax.plot(t, np.sqrt(1 - ab_cos), color=ORANGE, lw=2.5, ls="--", label=r"cosine: noise $\sqrt{1-\bar\alpha_t}$")
    ax.set_xlabel("diffusion step $t$")
    ax.set_xlim(0, T_STEPS)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="center right", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "diffusion_schedules.png", dpi=DPI)
    plt.close(fig)


def diffusion_reverse_1d():
    from matplotlib.colors import PowerNorm

    rng = np.random.default_rng(3)
    samples, traj = ddpm_sample(DATA_1D.eps_star, 20_000, 1, rng, keep_every=5)
    traj = np.array(traj)[:, :, 0]
    t_kept = np.arange(T_STEPS, -1, -5)

    ys = np.linspace(-3.5, 3.5, 351)
    dens = np.array([np.exp(DATA_1D.log_density(ys[:, None], ABAR[t])) for t in t_kept]).T

    true = np.exp(DATA_1D.log_density(ys[:, None], 1.0))
    m_true = np.sum(DATA_1D.w * DATA_1D.m[:, 0])
    var_true = np.sum(DATA_1D.w * (DATA_1D.s**2 + DATA_1D.m[:, 0] ** 2)) - m_true**2
    print(f"  reverse samples: P(x<0) {np.mean(samples < 0):.3f} (true {DATA_1D.w[0]:.3f}), "
          f"mean {samples.mean():.3f} (true {m_true:.3f}), std {samples.std():.3f} "
          f"(true {np.sqrt(var_true):.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [3.2, 1]})
    ax = axes[0]
    ax.pcolormesh(t_kept, ys, dens, cmap="Greys", norm=PowerNorm(0.5), shading="auto")
    for i in range(30):
        ax.plot(t_kept, traj[:, i], lw=0.9, color=ORANGE if traj[-1, i] < 0 else BLUE, alpha=0.85)
    ax.set_xlim(T_STEPS, 0)
    ax.set_ylim(ys[0], ys[-1])
    ax.set_xlabel(r"diffusion step $t$ (sampling runs from $t = T$ to $t = 0$)")
    ax.set_ylabel("$x_t$")
    ax.set_title(r"Marginals $q(x_t)$ (grey) and 30 reverse-process trajectories")

    ax = axes[1]
    ax.hist(samples[:, 0], bins=90, range=(ys[0], ys[-1]), density=True, orientation="horizontal",
            color=BLUE, alpha=0.5, label="samples")
    ax.plot(true, ys, color="k", lw=2, label="data density")
    ax.set_xlabel("density")
    ax.set_title("At $t = 0$")
    ax.legend(frameon=False, fontsize=11, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "diffusion_reverse_1d.png", dpi=DPI)
    plt.close(fig)


def diffusion_score_field():
    ring = ring_mixture()
    g = np.linspace(-3, 3, 241)
    X, Y = np.meshgrid(g, g)
    grid = np.stack([X.ravel(), Y.ravel()], 1)
    q = np.linspace(-2.8, 2.8, 21)
    QX, QY = np.meshgrid(q, q)
    qgrid = np.stack([QX.ravel(), QY.ravel()], 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, t in zip(axes, (400, 30)):
        ab = ABAR[t]
        logd = ring.log_density(grid, ab).reshape(X.shape)
        ax.contourf(X, Y, np.exp(logd), levels=20, cmap="Blues")
        sc = ring.score(qgrid, ab)
        norm = np.linalg.norm(sc, axis=1, keepdims=True) + 1e-12
        ax.quiver(QX.ravel(), QY.ravel(), *(sc / norm).T, color="k", scale=28, width=0.004)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(True)
        ax.set_title(rf"$t = {t}$: noise std $\sqrt{{1-\bar\alpha_t}} = {np.sqrt(1 - ab):.2f}$")
    fig.suptitle(r"Score $\nabla_x \log q(x_t)$ (arrow direction) over the noised density", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "diffusion_score_field.png", dpi=DPI)
    plt.close(fig)


def diffusion_guidance():
    rng = np.random.default_rng(4)
    ang = np.pi / 2 + 2 * np.pi * np.arange(3) / 3
    means = 1.2 * np.stack([np.cos(ang), np.sin(ang)], 1)
    uncond = Mixture(np.full(3, 1 / 3), means, np.full(3, 0.45))
    conds = [Mixture([1.0], means[c:c + 1], [0.45]) for c in range(3)]
    colors = [BLUE, ORANGE, GREEN]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, w in zip(axes, (0, 1, 4)):
        for c in range(3):
            def eps_fn(x, t, c=c):
                return (1 + w) * conds[c].eps_star(x, t) - w * uncond.eps_star(x, t)

            xs, _ = ddpm_sample(eps_fn, 400, 2, rng)
            ax.scatter(xs[:, 0], xs[:, 1], s=4, color=colors[c], alpha=0.6)
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(True)
        ax.set_title(f"$w = {w}$" + ("  (no guidance)" if w == 0 else ""))
    fig.suptitle("Class-conditional samples (one colour per class $c$)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "diffusion_guidance.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    coin_kl_check()
    kl_gaussians()
    elbo_gap()
    grad_variance()
    kl_prior_landscape()
    diagram_generative()
    diagram_vae_forward()
    diffusion_checks()
    diffusion_forward_image()
    diffusion_chain()
    diffusion_schedules()
    diffusion_reverse_1d()
    diffusion_score_field()
    diffusion_guidance()
