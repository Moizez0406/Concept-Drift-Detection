import numpy as np
import matplotlib.pyplot as plt
from itertools import islice
from river.datasets import synth

OLD, NEW = 3.0, 7.0   # center before / after drift
R = 2.5               # circle radius

CLASS0 = "#3498db"
CLASS1 = "#e74c3c"
CIRCLE = "#2c3e50"
CIRCLE_NEW = "#e67e22"


def _drift_probability(t, drift_at, width):
    return 1 / (1 + np.exp(-4 * (t - drift_at) / width))


# CUSTOM SUPERVISED stream (drifting circle, with labels)
# Only the labeling rule moves: P(y|X) changes, P(X) stays uniform.
# Returns:  X (n,2), y (n,), t (n,), theta (n,), p (n,)

def make_stream(drift_type, n=5000, drift_at=2500, width=2000, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n, 2))
    t = np.arange(n)
    p = _drift_probability(t, drift_at, width)

    if drift_type == "abrupt":
        theta = np.where(t < drift_at, OLD, NEW)
    elif drift_type == "incremental":
        theta = (1 - p) * OLD + p * NEW
    elif drift_type == "gradual":
        use_new = rng.random(n) < p
        theta = np.where(use_new, NEW, OLD)
    else:
        raise ValueError(drift_type)

    y = ((X[:, 0] - theta) ** 2 + (X[:, 1] - theta) ** 2 <= R ** 2).astype(int)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return X, y, t, theta, p


# CUSTOM UNSUPERVISED stream (drifting Gaussian cloud, NO labels)
# The data itself moves: P(X) changes, so drift is visible without labels.
# Returns:  X (n,2), t (n,), mu (n,), p (n,)

def make_stream_unsup(drift_type, n=5000, drift_at=2500, width=2000, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    p = _drift_probability(t, drift_at, width)

    if drift_type == "abrupt":
        mu = np.where(t < drift_at, OLD, NEW)
    elif drift_type == "incremental":
        mu = (1 - p) * OLD + p * NEW
    elif drift_type == "gradual":
        mu = np.where(rng.random(n) < p, NEW, OLD)
    else:
        raise ValueError(drift_type)

    X = rng.normal(loc=mu[:, None], scale=scale, size=(n, 2))
    return X, t, mu, p


# STANDARD river SEA stream (ready-made benchmark, with labels)
# Returns:  X (n,3), y (n,), t (n,), p (n,)

def make_stream_sea(drift_type, n=5000, drift_at=2500, width=2000, noise=0.05,
                    variant_old=2, variant_new=3, seed=42):
    if drift_type == "abrupt":
        width = 50
    elif drift_type != "gradual":
        raise ValueError("SEA only supports 'abrupt' and 'gradual'")

    stream = synth.ConceptDriftStream(
        stream=synth.SEA(variant=variant_old, noise=noise, seed=seed),
        drift_stream=synth.SEA(variant=variant_new, noise=noise, seed=seed),
        position=drift_at, width=width, seed=seed,
    )

    xs, ys = [], []
    for x, label in islice(stream, n):
        xs.append([x[k] for k in sorted(x)])
        ys.append(int(label))
    X, y = np.array(xs), np.array(ys)
    t = np.arange(n)
    p = _drift_probability(t, drift_at, width)
    return X, y, t, p


def plot_progression():
    fig, axes = plt.subplots(1, 3, figsize=(15, 3), sharey=True)
    for ax, dt in zip(axes, ["abrupt", "gradual", "incremental"]):
        _, _, t, theta, _ = make_stream(dt)
        ax.scatter(t[::100], theta[::100], s=40, alpha=0.8)
        ax.set_ylim(OLD - 0.6, NEW + 0.6)
        ax.set_title(dt.upper())
        ax.set_xlabel("time (instance index)")
    axes[0].set_ylabel("circle center position")
    axes[0].set_yticks([OLD, NEW])
    axes[0].set_yticklabels(["OLD (3,3)", "NEW (7,7)"])
    fig.suptitle("How the concept evolves over time", y=1.03)
    plt.tight_layout(); plt.show()


WINDOWS = [(0, 500), (2000, 2500), (2500, 3000), (3000, 3500), (4500, 5000)]
PANEL_LW = [2.0] * len(WINDOWS)
SEA_THRESH = {0: 8, 1: 9, 2: 7, 3: 9.5}

def plot_snapshots(drift_type, source="supervised", variant_old=2, variant_new=3):
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(18, 3.8),
                             sharex=True, sharey=True)

    if source == "supervised":
        X, y, t, theta, p = make_stream(drift_type)
    elif source == "unsup":
        X, t, mu, p = make_stream_unsup(drift_type)
    elif source == "sea":
        X, y, t, p = make_stream_sea(drift_type,
                                     variant_old=variant_old,
                                     variant_new=variant_new)
    else:
        raise ValueError(source)

    xs_line = np.linspace(0, 10, 100)

    for k, (ax, (t0, t1)) in enumerate(zip(axes, WINDOWS)):
        m = (t >= t0) & (t < t1)
        mid = (t0 + t1) // 2
        lw = PANEL_LW[k]

        # ---- points ----
        if source == "unsup":
            ax.scatter(X[m, 0], X[m, 1], s=8, alpha=0.5, c=CIRCLE)
        else:
            for cls, col in [(0, CLASS0), (1, CLASS1)]:
                s = m & (y == cls)
                ax.scatter(X[s, 0], X[s, 1], s=8, alpha=0.5, c=col)

        # ---- boundary / center overlay + title ----
        title = f"t = {t0}-{t1}"
        if drift_type == "gradual":
            title += f"\nP(new) = {p[mid]:.2f}"

        if source == "supervised":
            if drift_type == "gradual":
                ax.add_patch(plt.Circle((OLD, OLD), R, fill=False,
                                        color=CIRCLE, lw=lw, ls="--"))
                ax.add_patch(plt.Circle((NEW, NEW), R, fill=False,
                                        color=CIRCLE_NEW, lw=lw, ls=":"))
            else:
                ax.add_patch(plt.Circle((theta[mid], theta[mid]), R,
                                        fill=False, color=CIRCLE, lw=lw))

        elif source == "unsup":
            if drift_type == "gradual":
                ax.plot(OLD, OLD, marker="x", ms=12, mew=2, color=CIRCLE_NEW)
                ax.plot(NEW, NEW, marker="x", ms=12, mew=2, color=CLASS1)
            else:
                ax.plot(mu[mid], mu[mid], marker="x", ms=12, mew=2, color=CLASS1)

        elif source == "sea":
            th_old, th_new = SEA_THRESH[variant_old], SEA_THRESH[variant_new]
            if drift_type == "gradual":
                ax.plot(xs_line, th_old - xs_line, color=CIRCLE, lw=lw, ls="--")
                ax.plot(xs_line, th_new - xs_line, color=CIRCLE_NEW, lw=lw, ls=":")
            else:
                th = (1 - p[mid]) * th_old + p[mid] * th_new
                ax.plot(xs_line, th - xs_line, color=CIRCLE, lw=lw)
                title += f"\nθ ≈ {th:.2f}"

        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xlabel("x1")

    axes[0].set_ylabel("x2")
    fig.suptitle(f"Snapshots - {source} / {drift_type.upper()}", y=1.04)
    plt.tight_layout(); plt.show()
