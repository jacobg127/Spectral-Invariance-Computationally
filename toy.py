import numpy as np
import matplotlib.pyplot as plt

# ===============================
# 2D Spectral Invariance Toy Model
# ===============================
#
# Geometry: 2D conformally flat metric
#   g_ij = exp(2 phi) delta_ij
#   sqrt(g) = exp(2 phi)
#
# Compensatory constraint (discrete):
#   |psi|^2 sqrt(g) = 1 / N_cells  (pointwise)
#   => |psi|^2 = (1 / N_cells) * exp(-2 phi)
#   => psi = (1 / sqrt(N_cells)) * exp(-phi)
#
# Laplace–Beltrami in 2D conformal metric:
#   Δ_g psi = exp(-2 phi) * Δ_flat psi
#
# Local effective eigenvalue:
#   lambda_eff = (Δ_g psi) / psi
#
# We evolve phi to reduce spatial variance of lambda_eff:
#   phi_{new} = phi - lr * (lambda_eff - lambda_mean)
#
# This is a heuristic gradient-like flow that tries to
# enforce a constant eigenvalue across the grid.


def laplacian_flat(f):
    """
    2D discrete Laplacian with periodic boundary conditions.
    Δ_flat f = sum of nearest neighbors - 4 f
    """
    return (
        np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=0)
        + np.roll(f, 1, axis=1)
        + np.roll(f, -1, axis=1)
        - 4.0 * f
    )


def compute_psi(phi):
    """
    Given phi(x,y), enforce the compensatory relation:
        |psi|^2 sqrt(g) = 1 / N_cells  (pointwise)
    with sqrt(g) = exp(2 phi)
    => |psi|^2 = (1/N_cells) * exp(-2 phi)
    We take psi real and positive for the toy model:
        psi = (1/sqrt(N_cells)) * exp(-phi)
    """
    N_cells = phi.size
    psi = np.exp(-phi) / np.sqrt(N_cells)
    return psi


def laplace_beltrami(phi, psi):
    """
    Δ_g psi = exp(-2 phi) * Δ_flat psi    (2D conformal metric)
    """
    return np.exp(-2.0 * phi) * laplacian_flat(psi)


def step(phi, lr):
    """
    One evolution step:
      1. Compute psi from phi (compensatory relation)
      2. Compute Δ_g psi
      3. Compute local effective eigenvalue lambda_eff
      4. Update phi to reduce variance of lambda_eff
    """
    psi = compute_psi(phi)
    delta_g_psi = laplace_beltrami(phi, psi)

    # Avoid division by zero with a tiny epsilon
    eps = 1e-12
    lambda_eff = delta_g_psi / (psi + eps)

    lambda_mean = lambda_eff.mean()
    lambda_var = lambda_eff.var()

    # Flow: push phi in direction that flattens lambda_eff
    # Points with lambda_eff > mean are pushed down, etc.
    phi_new = phi - lr * (lambda_eff - lambda_mean)

    return phi_new, lambda_eff, lambda_mean, lambda_var


def run_simulation(
    N=32,
    steps=2000,
    lr=0.05,
    log_every=100,
    seed=0,
):
    """
    Run the 2D SI toy model.

    Parameters
    ----------
    N : int
        Grid size (N x N).
    steps : int
        Number of evolution steps.
    lr : float
        Learning rate for phi updates.
    log_every : int
        How often to print diagnostics.
    seed : int
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    # Start with a small random geometry (phi)
    phi = rng.normal(loc=0.0, scale=0.2, size=(N, N))

    history_var = []
    history_mean = []

    for t in range(steps):
        phi, lambda_eff, lambda_mean, lambda_var = step(phi, lr)
        history_var.append(lambda_var)
        history_mean.append(lambda_mean)

        if t % log_every == 0 or t == steps - 1:
            print(
                f"Step {t:5d} | "
                f"lambda_mean = {lambda_mean: .5e}, "
                f"lambda_var = {lambda_var: .5e}"
            )

    # Final psi and lambda_eff
    psi = compute_psi(phi)
    delta_g_psi = laplace_beltrami(phi, psi)
    lambda_eff = delta_g_psi / (psi + 1e-12)

    # ---- Plot results ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    im0 = axes[0, 0].imshow(phi, origin="lower")
    axes[0, 0].set_title("phi(x,y) (conformal factor)")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(lambda_eff, origin="lower")
    axes[0, 1].set_title("lambda_eff(x,y)")
    plt.colorbar(im1, ax=axes[0, 1])

    axes[1, 0].plot(history_var)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("step")
    axes[1, 0].set_ylabel("Var(lambda_eff)")
    axes[1, 0].set_title("Variance of local eigenvalue")

    axes[1, 1].plot(history_mean)
    axes[1, 1].set_xlabel("step")
    axes[1, 1].set_ylabel("Mean(lambda_eff)")
    axes[1, 1].set_title("Global eigenvalue (approx. Λ)")

    plt.tight_layout()
    plt.show()

    return phi, psi, lambda_eff, np.array(history_mean), np.array(history_var)


if __name__ == "__main__":
    # You can tweak N, steps, and lr here
    phi, psi, lambda_eff, hist_mean, hist_var = run_simulation(
        N=32,
        steps=2000,
        lr=0.05,
        log_every=100,
        seed=1,
    )
