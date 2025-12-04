import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# FULL 4D (3+1)D SPECTRAL INVARIANCE SIMULATION
# ==========================================
#
# Metric:
#     ds^2 = -dt^2 + exp(2φ(t,x,y,z)) δ_ij dx^i dx^j
#
# Compensatory Relation:
#     |ψ|^2 sqrt(g) = const
#     sqrt(g) = exp(3φ)
#     => |ψ|^2 = const * exp(-3φ)
#     => ψ = A * exp(-3φ/2)
#
# Laplace-Beltrami in 3+1:
#     Δ_g ψ = -exp(-2φ) ∂_t^2 ψ + exp(-2φ) Δ_flat ψ
#
# SI demands Δ_g ψ / ψ = constant across spacetime.
# We enforce this via gradient flow in φ:
#
#     φ_new = φ - lr * (λ_eff - λ_mean)
#
# This is a 4D smoothing PDE driving the geometry
# toward a maximally symmetric SI spacetime.
# ==========================================

def laplacian_flat_3d(f):
    """3D periodic Laplacian on (x,y,z)."""
    return (
        np.roll(f, 1, axis=1)
        + np.roll(f, -1, axis=1)
        + np.roll(f, 1, axis=2)
        + np.roll(f, -1, axis=2)
        + np.roll(f, 1, axis=3)
        + np.roll(f, -1, axis=3)
        - 6.0 * f
    )

def second_time_derivative(f):
    """Second derivative in time (axis=0) with periodic BC."""
    return (
        np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=0)
        - 2.0 * f
    )

def compute_psi(phi):
    """
    From the compensatory relation:
        |ψ|^2 = exp(-3φ) / N_total
        ψ = (1/sqrt(N)) * exp(-3φ/2)
    """
    N = phi.size
    return np.exp(-1.5 * phi) / np.sqrt(N)

def laplace_beltrami(phi, psi):
    """
    Δ_g ψ = -exp(-2φ) ∂_t^2 ψ + exp(-2φ) Δ_flat ψ
    """
    e2 = np.exp(-2.0 * phi)
    lap_t = second_time_derivative(psi)
    lap_s = laplacian_flat_3d(psi)

    return e2 * (lap_s - lap_t)

def step(phi, lr):
    """
    One update step in full spacetime.
    """
    psi = compute_psi(phi)

    delta_g_psi = laplace_beltrami(phi, psi)
    eps = 1e-12
    lambda_eff = delta_g_psi / (psi + eps)

    lambda_mean = lambda_eff.mean()
    lambda_var = lambda_eff.var()

    # Spectral invariance gradient flow
    phi_new = phi - lr * (lambda_eff - lambda_mean)

    return phi_new, lambda_eff, lambda_mean, lambda_var

def run_4d_sim(
    T=64,
    N=16,
    steps=500,
    lr=0.01,
    seed=0
):
    """
    Simulate SI spacetime in 3+1 dimensions.

    Grid shape:
        (T, X, Y, Z)
    """
    rng = np.random.default_rng(seed)

    # Random initial spacetime geometry
    phi = rng.normal(0.0, 0.1, size=(T, N, N, N))

    hist_mean = []
    hist_var = []

    for i in range(steps):
        phi, lam_eff, lam_mean, lam_var = step(phi, lr)
        hist_mean.append(lam_mean)
        hist_var.append(lam_var)

        if i % 50 == 0 or i == steps - 1:
            print(
                f"Step {i:4d} | "
                f"lambda_mean={lam_mean:+.5e}, "
                f"var={lam_var:.5e}"
            )

    # Slice for visualization (t = middle)
    mid = T // 2
    phi_slice = phi[mid]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(phi_slice[:, :, 0], origin='lower')
    plt.title("φ(t_mid, x, y, z=0)")
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.plot(hist_var)
    plt.yscale("log")
    plt.title("Variance of λ_eff across spacetime")
    plt.xlabel("step")
    plt.ylabel("Var")

    plt.tight_layout()
    plt.show()

    return phi, hist_mean, hist_var


if __name__ == "__main__":
    phi, mean_hist, var_hist = run_4d_sim(
        T=64,
        N=16,
        steps=500,
        lr=0.01
    )
