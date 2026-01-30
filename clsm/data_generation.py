import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

class LatentFeatureDataset(object):

    def __init__(self, options):
        self.seed = options.seed
        np.random.seed(self.seed)

        # Relevant feature space parameters
        self.n_latent_dim = options.n_latent_dim
        self.relevant_features = options.relevant_features
        self.single_feature_var = options.single_feature_var
        self.pairs_of_feature_cov = options.pairs_of_feature_cov
        self.feature_sample_range = options.feature_sample_range

        # Extra feature space parameters
        self.extra_features = options.extra_features
        self.extra_features_res = options.extra_features_res
        self.noise_correlation = options.noise_correlation
        self.extra_feature_variance = options.extra_feature_variance
        if self.extra_features > 0:
            self.noise_structure_dim = np.ones(self.extra_features) * self.extra_features_res

        # Observation space parameters
        self.obs_dim = options.obs_dim
        self.decoder_func = options.decoder_func
        self.decoder_weights = options.decoder_weights
        self.decoder_bias = options.decoder_bias

        # Outlier parameters
        self.n_high_freq_objects = options.n_high_freq_objects
        self.high_freq_objects_spread = options.high_freq_objects_spread
        self.proportion_of_outlier_trials = options.proportion_of_outlier_trials

        # Dataset parameters
        self.dataset_size = options.dataset_size

    def initialize_data_structure(self):
        self.rel_f_cov = create_covariance_matrix(self.relevant_features,
                                                  self.single_feature_var, self.pairs_of_feature_cov)
        self.extra_features_map = []
        if self.extra_features > 0:
            for i in range(self.irrelevant_features):
                noise_map = smooth_nd_noise(ndim=self.relevant_features,
                                            dim_size=self.noise_structure_dim,
                                            noise_correlation=self.noise_correlation,
                                            variance=self.extra_feature_variance,)

    def sample_latent_features(self):
        # Sample relevant features uniformly
        relevant = np.random.uniform(0, 1, size=(self.relevant_features,))
        # Sample irrelevant features from N(0.5, 0.1)
        irrelevant = np.random.normal(0.5, 0.1, size=(self.irrelevant_features,))
        latent_features = np.concatenate([relevant, irrelevant])
        return latent_features


def create_covariance_matrix(n_dims, variance, correlations):
    """
    Create a covariance matrix from variance and correlations.
    (Thanks Claude)
    Parameters:
    -----------
    n_dims : int
        Number of dimensions (size of the matrix)
    variance : float
        Variance for all diagonal elements (same for each axis)
    correlations : array-like
        Vector of correlation coefficients for all pairs of variables.
        Should have length n_dims * (n_dims - 1) / 2, containing the
        upper triangular correlations in row-major order:
        [rho_01, rho_02, ..., rho_0(n-1), rho_12, rho_13, ..., rho_(n-2)(n-1)]


    Returns:
    --------
    cov_matrix : numpy.ndarray
        The n_dims x n_dims covariance matrix
    """
    # Initialize the covariance matrix
    cov_matrix = np.zeros((n_dims, n_dims))

    # Set diagonal elements (variances)
    np.fill_diagonal(cov_matrix, variance)

    # Standard deviation (same for all dimensions)
    std_dev = np.sqrt(variance)

    # Fill in the off-diagonal elements (covariances)
    corr_idx = 0
    for i in range(n_dims):
        for j in range(i + 1, n_dims):
            # Covariance = rho_ij * sigma_i * sigma_j
            covariance = correlations[corr_idx] * std_dev * std_dev
            cov_matrix[i, j] = covariance
            cov_matrix[j, i] = covariance  # Symmetric
            corr_idx += 1

    return cov_matrix


def smooth_nd_noise(
    ndim: int,
    dim_size,
    noise_correlation: float,
    variance: float = 1.0,
):
    """
    Generate ND smooth Gaussian noise.

    Parameters
    ----------
    ndim : int
        Number of dimensions.
    dim_size : int or tuple of ints
        Size of each dimension. If int, same size is used for all dimensions.
    noise_correlation : float
        Correlation length (standard deviation of Gaussian kernel, in pixels).
    variance : float
        Desired variance of the output noise.
    seed : int or None
        Random seed.

    Returns
    -------
    noise : ndarray
        ND smooth noise array.
    """

    if isinstance(dim_size, int):
        shape = (dim_size,) * ndim
    else:
        shape = tuple(dim_size)
        if len(shape) != ndim:
            raise ValueError("dim_size must have length ndim")

    # White noise
    noise = np.random.normal(0.0, 1.0, size=shape)

    # Smooth with Gaussian kernel
    smooth_noise = gaussian_filter(noise, sigma=noise_correlation, mode="reflect")

    # Normalize variance
    smooth_noise -= smooth_noise.mean()
    smooth_noise *= np.sqrt(variance / np.var(smooth_noise))

    return smooth_noise

def interpolate_nd_noise(
    noise: np.ndarray,
    limits,
    P: np.ndarray,
    method: str = "linear",
    bounds_error: bool = False,
    fill_value=None,
):
    """
    Interpolate ND noise at arbitrary points.

    Parameters
    ----------
    noise : ndarray
        ND array containing smooth noise.
    limits : sequence of tuples
        [(low_0, high_0), ..., (low_{N-1}, high_{N-1})]
    P : ndarray
        Query points, shape (p, ndim).
    method : str
        Interpolation method ("linear" or "nearest").
    bounds_error : bool
        Whether to raise error for out-of-bounds points.
    fill_value : float or None
        Value for out-of-bounds points if bounds_error=False.

    Returns
    -------
    z : ndarray
        Interpolated values, shape (p,).
    """

    ndim = noise.ndim

    if len(limits) != ndim:
        raise ValueError("limits must have length equal to noise.ndim")

    if P.shape[1] != ndim:
        raise ValueError("P must have shape (p, ndim)")

    # Build grid coordinates
    grid_axes = [
        np.linspace(lim[0], lim[1], noise.shape[d])
        for d, lim in enumerate(limits)
    ]

    interpolator = RegularGridInterpolator(
        grid_axes,
        noise,
        method=method,
        bounds_error=bounds_error,
        fill_value=fill_value,
    )

    z = interpolator(P)
    return z