"""Synthetic validation of gamma: KL mismatch after one interval of the reverse dynamics.

The process is VE (f = 0, g^2(t) = 2t), so p_t and its score are known in closed form.
An interval starts from a perturbed law q and is integrated with a constant gamma,
where gamma = 0 is the PF-ODE. Runs on the CPU.
"""

import os
import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

GAMMAS = np.array([0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])

#----------------------------------------------------------------------------
# Gaussian data N(0, S0^2). Everything is exact.

S0 = 0.5
M_HAT, S_HAT = 0.05, 0.55       # The imperfect score is the exact score of N(M_HAT, S_HAT^2).

def time_grid(n=4, t_max=80.0, t_min=0.002, rho=7.0):
    return (t_max ** (1 / rho) + np.arange(n + 1) / n * (t_min ** (1 / rho) - t_max ** (1 / rho))) ** rho

def gaussian_kl(m, V, v):
    """KL(N(m, V) || N(0, v))."""
    return 0.5 * (V / v + m ** 2 / v - 1 - np.log(V / v))

def kl_after_interval(t_cur, t_next, gamma, shift, scale, m_hat=0.0, s_hat=S0):
    """KL(q || p) at t_next when q = N(shift * std, scale * var) and p = N(0, var) at t_cur.

    The dynamics use the score of the data distribution N(m_hat, s_hat^2).
    """
    v_cur, v_next = S0 ** 2 + t_cur ** 2, S0 ** 2 + t_next ** 2
    w_cur, w_next = s_hat ** 2 + t_cur ** 2, s_hat ** 2 + t_next ** 2
    ratio = w_next / w_cur
    m = m_hat + (shift * np.sqrt(v_cur) - m_hat) * ratio ** ((1 + gamma) / 2)
    V = w_next + (scale * v_cur - w_cur) * ratio ** (1 + gamma)
    return gaussian_kl(m, V, v_next)

#----------------------------------------------------------------------------
# Gaussian mixture. Simulated with particles.

MIX_W = np.array([0.3, 0.5, 0.2])
MIX_MU = np.array([-1.0, 0.2, 1.25])
MIX_S = np.array([0.15, 0.2, 0.1])

def mixture_components(x, t):
    """Weighted density and score of each component of p_t at x."""
    var = MIX_S ** 2 + t ** 2
    d = x[..., None] - MIX_MU
    return MIX_W / np.sqrt(2 * np.pi * var) * np.exp(-d ** 2 / (2 * var)), -d / var

def mixture_pdf(x, t):
    return mixture_components(x, t)[0].sum(-1)

def mixture_score(x, t):
    density, score = mixture_components(x, t)
    return (density * score).sum(-1) / density.sum(-1)

def mixture_sample(n, t, rng):
    k = rng.choice(3, size=n, p=MIX_W)
    return MIX_MU[k] + np.sqrt(MIX_S[k] ** 2 + t ** 2) * rng.standard_normal(n)

def mixture_integrate(x, t_cur, t_next, gamma, rng, steps):
    """Euler-Maruyama steps of the reverse dynamics."""
    ts = np.linspace(t_cur, t_next, steps + 1)
    for t, s in zip(ts[:-1], ts[1:]):
        x = x + (1 + gamma) * t * mixture_score(x, t) * (t - s)
        if gamma > 0:
            x = x + np.sqrt(gamma * (t ** 2 - s ** 2)) * rng.standard_normal(x.shape)
    return x

def mixture_kl(x, t, lim=6.0, bins=240, sub=20):
    """Histogram estimate of KL(q || p_t) from particles x ~ q, with Miller-Madow bias correction."""
    count, _ = np.histogram(np.clip(x, -lim + 1e-9, lim - 1e-9), np.linspace(-lim, lim, bins + 1))
    grid = np.linspace(-lim, lim, bins * sub + 1)
    pdf = mixture_pdf(grid, t)
    p = ((pdf[:-1] + pdf[1:]) / 2).reshape(bins, sub).sum(1) * (grid[1] - grid[0])
    q, used = count / count.sum(), count > 0
    return np.sum(q[used] * np.log(q[used] / p[used])) - (used.sum() - 1) / (2 * count.sum())

def run_mixture(particles, steps, seed, t_cur=1.0, t_next=0.3, t_from=5.0):
    """The perturbed start is one coarse Euler step of the PF-ODE from t_from to t_cur."""
    rng = np.random.default_rng(seed)
    x = mixture_sample(particles, t_from, rng)
    x = x + t_from * mixture_score(x, t_from) * (t_from - t_cur)
    out = dict(start=x, inherited=mixture_kl(x, t_cur), kl=[], end={})
    noise = mixture_kl(mixture_sample(particles, t_next, rng), t_next)     # Exact samples, so the true KL is 0.
    print(f'mixture: inherited KL {out["inherited"]:.2e}, estimator noise {noise:.1e}')
    for gamma in GAMMAS:
        out['end'][float(gamma)] = end = mixture_integrate(x, t_cur, t_next, gamma, rng, steps)
        out['kl'].append(mixture_kl(end, t_next))
        print(f'mixture: gamma {gamma:g}, KL {out["kl"][-1]:.2e}', flush=True)
    return out

#----------------------------------------------------------------------------
# Figures.

ZERO = 10 ** -3.8               # Where gamma = 0 is drawn on the log axis.
COLORS = ['#A50F15', '#E4500B', '#E3A900']
DASHED = dict(color='#222222', lw=0.8, ls='--')

def gamma_axis(ax, gamma_max):
    ticks = [ZERO, 1e-3, 1e-2, 1e-1, 1] + [gamma_max] * (gamma_max > 1)
    ax.set_xscale('log')
    ax.set_xlim(ZERO / 1.7, gamma_max * 1.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(['0', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '1'] + [f'{gamma_max:g}'] * (gamma_max > 1))
    ax.minorticks_off()
    ax.set_xlabel(r'$\gamma$')
    ax.grid(True, lw=0.4, ls='--')

def plot_kl(ax, f, gammas, color, label=None):
    """Curve of f(gamma), dashed between 0 and the first positive value."""
    fine = np.geomspace(gammas[1], gammas[-1], 200)
    ax.plot([ZERO, gammas[1]], f(gammas[:2]), color=color, lw=1.1, ls='--')
    ax.plot(fine, f(fine), color=color, lw=1.1)
    ax.plot(np.where(gammas > 0, gammas, ZERO), f(gammas), 'o', color=color, ms=3, label=label)

def save(fig, outdir, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(outdir, name))
    plt.close(fig)

def plot_gaussian(outdir):
    t = time_grid()
    intervals = [(t[1], t[2]), (t[2], t[3]), (1.0, 0.5)]
    names = [rf'${a:.3g}\rightarrow{b:.3g}$' for a, b in intervals]
    inherited = kl_after_interval(1.0, 1.0, 0, 0.1, 1.2)

    # Main text: (a) exact score, (b)-(d) imperfect score on the second interval.
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.6))
    axs[0].axhline(inherited, **DASHED)
    for (a, b), name, color in zip(intervals, names, COLORS):
        plot_kl(axs[0], lambda g: kl_after_interval(a, b, g, 0.1, 1.2), GAMMAS[GAMMAS <= 1], color, name)
        print(f'exact score, {a:.3g} -> {b:.3g}:', np.round(kl_after_interval(a, b, GAMMAS, 0.1, 1.2), 5))
    gamma_axis(axs[0], 1)
    axs[0].set_title('(a) Exact score, three intervals')
    axs[0].set_ylabel('KL after the interval')
    axs[0].legend()

    a, b = intervals[1]
    score_error = gaussian_kl(M_HAT, S_HAT ** 2 + b ** 2, S0 ** 2 + b ** 2)
    cases = [('(b) No inherited mismatch', 0.0, 1.0), ('(c) Small inherited mismatch', 0.0, 1.05),
             ('(d) Large inherited mismatch', 0.1, 1.2)]
    for ax, (title, shift, scale) in zip(axs[1:], cases):
        f = lambda g: kl_after_interval(a, b, g, shift, scale, M_HAT, S_HAT)
        kl = f(GAMMAS)
        best = int(np.argmin(kl))
        ax.axhline(score_error, label='score error', **DASHED)
        plot_kl(ax, f, GAMMAS, COLORS[0])
        ax.plot(max(GAMMAS[best], ZERO), kl[best], '*', color='#1F6FB5', ms=9, label=rf'best $\gamma={GAMMAS[best]:g}$')
        gamma_axis(ax, 5)
        ax.set_title(title)
        ax.legend()
        print(f'{title}: KL {kl[0]:.4f} at gamma 0, {kl[best]:.4f} at gamma {GAMMAS[best]:g}, score error {score_error:.4f}')
    save(fig, outdir, 'synthetic_validation.pdf')

    # Appendix: zoom on small gamma, relative to the inherited KL.
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.axhline(1, **DASHED)
    small = np.linspace(0, 0.01, 101)
    for (a, b), name, color in zip(intervals, names, COLORS):
        ax.plot(small, kl_after_interval(a, b, small, 0.1, 1.2) / inherited, color=color, lw=1.1, label=name)
    ax.set_xlabel(r'$\gamma$')
    ax.set_ylabel('KL after / KL before')
    ax.set_title(r'Exact score, $\gamma\leq0.01$')
    ax.grid(True, lw=0.4, ls='--')
    ax.legend()
    save(fig, outdir, 'synthetic_small_gamma.pdf')

def plot_mixture(outdir, particles, steps, seed):
    out = run_mixture(particles, steps, seed)
    xs = np.linspace(-2.8, 2.8, 800)
    hist = dict(bins=430, range=(-6, 6), density=True, histtype='step', lw=1.1)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6))

    axs[0].fill_between(xs, mixture_pdf(xs, 0.0), color='#D0D0D0', lw=0, label='data')
    axs[0].plot(xs, mixture_pdf(xs, 1.0), color='#222222', lw=0.9, label='target $p_{t_i}$')
    axs[0].hist(out['start'], color=COLORS[0], label='perturbed $q_{t_i}$', **hist)
    axs[0].set_title('(a) Start of the interval, $t_i=1$')

    axs[1].fill_between(xs, mixture_pdf(xs, 0.3), color='#D0D0D0', lw=0, label='target $p_{t_{i+1}}$')
    axs[1].hist(out['end'][0.0], color=COLORS[1], label=r'PF-ODE ($\gamma=0$)', **hist)
    axs[1].hist(out['end'][1.0], color=COLORS[0], label=r'$\gamma=1$', **hist)
    axs[1].set_title('(b) End of the interval, $t_{i+1}=0.3$')

    axs[2].axhline(out['inherited'], label='KL before the interval', **DASHED)
    axs[2].plot(np.where(GAMMAS > 0, GAMMAS, ZERO), out['kl'], '-o', color=COLORS[0], lw=1.1, ms=3)
    axs[2].axhspan(2e-6, 1e-5, color='#EDEDED', lw=0, label='estimator noise')
    axs[2].set_yscale('log')
    axs[2].set_ylim(2e-6, 6e-2)
    gamma_axis(axs[2], 5)
    axs[2].set_title('(c) KL after the interval')

    for ax in axs[:2]:
        ax.set_xlim(-2.8, 2.8)
        ax.set_xlabel('$x$')
        ax.set_ylabel('density')
    for ax in axs:
        ax.legend()
    save(fig, outdir, 'synthetic_mixture.pdf')

#----------------------------------------------------------------------------

@click.command()
@click.option('--outdir', help='Where to save the figures', default='outputs/toy', show_default=True)
@click.option('--particles', help='Particles for the mixture', type=int, default=400_000, show_default=True)
@click.option('--steps', help='Euler-Maruyama steps for the mixture', type=int, default=600, show_default=True)
@click.option('--seed', help='Random seed', type=int, default=0, show_default=True)
def main(outdir, particles, steps, seed):
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8,
                         'legend.fontsize': 6.5, 'pdf.fonttype': 42})
    plot_gaussian(outdir)
    plot_mixture(outdir, particles, steps, seed)

if __name__ == '__main__':
    main()
