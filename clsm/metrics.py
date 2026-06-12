import numpy as np


def mean_pairwise_distance(encoded_points):
    """
    Average Euclidean distance between all pairs of encoded points.

    Goes to 0 when all points collapse to a single location.
    Scale-dependent, so meaningful when comparing across buffer sizes
    with the same agent/space.

    Parameters
    ----------
    encoded_points : (N, sim_dim) array

    Returns
    -------
    float
    """
    diff = encoded_points[:, np.newaxis, :] - encoded_points[np.newaxis, :, :]  # (N, N, sim_dim)
    dists = np.sqrt((diff ** 2).sum(axis=-1))  # (N, N)
    n = len(encoded_points)
    # sum upper triangle only (exclude diagonal) and normalise
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    n_pairs = n * (n - 1) / 2
    return float(dists[mask].sum() / n_pairs)


def participation_ratio(encoded_points):
    """
    Participation ratio of the covariance of encoded points.

    Defined as (sum(λ_i))^2 / sum(λ_i^2) where λ_i are the eigenvalues
    of the covariance matrix.

    Interpretation:
      - equals sim_dim when variance is spread equally across all dimensions
      - approaches 1 when variance is concentrated on a single axis
      - goes toward 0/undefined as points collapse to a single point
        (all eigenvalues → 0); returns 0.0 in that degenerate case

    Parameters
    ----------
    encoded_points : (N, sim_dim) array

    Returns
    -------
    float in [1, sim_dim]
    """
    cov = np.cov(encoded_points.T)  # (sim_dim, sim_dim)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.clip(eigenvalues, 0, None)  # numerical safety
    sum_sq = np.sum(eigenvalues ** 2)
    if sum_sq < 1e-12:
        return 0.0
    return float(np.sum(eigenvalues) ** 2 / sum_sq)


def linear_r2(latent_points, encoded_points):
    """
    R² of the best-fit linear map from latent space to encoded space.

    Fits an affine map  encoded ≈ latent @ A + c  via ordinary least squares
    and returns the coefficient of determination averaged across encoded dims.

    A score of 1 means the learned geometry is a perfect linear image of the
    true latent structure. Degrades gracefully: a collapsed space or a
    topologically wrong representation both produce low R².

    Works for any latent structure — pass the raw latent coordinates
    (e.g. (θ,) for a 1-D ring, (cos θ, sin θ) for periodic 1-D,
    (cos θ, sin θ, t) for a helix, etc.).

    Parameters
    ----------
    latent_points  : (N, latent_dim) array  — true latent coordinates
    encoded_points : (N, sim_dim)    array  — agent's encoded coordinates

    Returns
    -------
    float  — mean R² across all encoded dimensions
    """
    latent_points  = np.atleast_2d(latent_points)
    encoded_points = np.atleast_2d(encoded_points)

    # Add bias column
    N = latent_points.shape[0]
    X = np.hstack([latent_points, np.ones((N, 1))])   # (N, latent_dim+1)
    Y = encoded_points                                  # (N, sim_dim)

    # Least-squares fit
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)  # (latent_dim+1, sim_dim)
    Y_pred = X @ coeffs                                    # (N, sim_dim)

    # R² per dimension, then average
    ss_res = ((Y - Y_pred) ** 2).sum(axis=0)
    ss_tot = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    # avoid division by zero for constant dimensions
    r2_per_dim = np.where(ss_tot < 1e-12, 0.0, 1.0 - ss_res / ss_tot)
    return float(r2_per_dim.mean())
