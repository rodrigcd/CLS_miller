import jax.numpy as jnp
from jax import jit, vmap, value_and_grad
from functools import partial
import numpy as np
import copy

class FixedSimSpaceAgent:
    """
    Agent that operates directly in similarity space with a fixed, non-learnable
    beta. No encoder — the caller passes similarity-space coordinates directly.

    Generalization probability:
        P(j* | probe, {sj}) = (exp(-β·d_{j*}) + Δ) / (Σ_j exp(-β·d_j) + K·Δ)

    where d_j = ||probe_s - sj_s||, Δ = decision_noise, K = n_objects_per_trial.

    Required options fields
    -----------------------
    beta (or initial_beta) : fixed scalar decay rate
    decision_noise         : Δ, additive noise floor
    n_objects_per_trial    : K
    seed                   : int
    """

    def __init__(self, options):
        self.default_options     = options
        self.beta                = float(getattr(options, 'beta', options.initial_beta))
        self.decision_noise      = options.decision_noise
        self.n_objects_per_trial = options.n_objects_per_trial
        # If set, use periodic (wrapped) distance with this period instead of Euclidean.
        self.period              = getattr(options, 'period', None)
        # Std-dev of Gaussian measurement noise added to each (si - sj) vector.
        # sigma=0 recovers exact distances.
        self.sigma               = float(getattr(options, 'sigma', 0.0))
        self.print_attribute_shapes()

    def reset_parameters(self):
        self.__init__(self.default_options)

    def replace_attribute(self, attr_name, new_value):
        setattr(self, attr_name, new_value)

    def print_attribute_shapes(self):
        for name, value in vars(self).items():
            if hasattr(value, 'shape'):
                print(f"{name}: {value.shape}")
            elif isinstance(value, (int, float, complex, bool)):
                print(f"{name}: scalar ({type(value).__name__}) = {value}")
            else:
                print(f"{name}: {type(value).__name__}")

    def batch_gen_prob(self, probe_s_array, all_sj_array, closest_to_probe_array):
        """
        Parameters
        ----------
        probe_s_array          : (batch, sim_dim)
        all_sj_array           : (batch, n_objects, sim_dim)
        closest_to_probe_array : (batch, n_objects) one-hot

        Returns
        -------
        gen_prob : (batch,)
        """
        if self.sigma > 0.0:
            noise = np.random.normal(0.0, self.sigma, size=all_sj_array.shape)
            if self.period is not None:
                return batch_gen_prob_noisy_periodic(
                    probe_s_array, all_sj_array, closest_to_probe_array,
                    self.beta, self.decision_noise, self.period, noise)
            return batch_gen_prob_noisy(
                probe_s_array, all_sj_array, closest_to_probe_array,
                self.beta, self.decision_noise, noise)
        if self.period is not None:
            return batch_gen_prob_scalar_periodic(
                probe_s_array, all_sj_array, closest_to_probe_array,
                self.beta, self.decision_noise, self.period)
        return batch_gen_prob_scalar(
            probe_s_array, all_sj_array, closest_to_probe_array,
            self.beta, self.decision_noise)

    def negative_log_likelihood(self, probe_s_array, all_sj_array, closest_to_probe_array):
        gp = self.batch_gen_prob(probe_s_array, all_sj_array, closest_to_probe_array)
        return float(-jnp.mean(jnp.log(gp + 1e-10)))

def safe_exp(x):
    # Clip x to avoid overflow (approx 88 for float32)
    return jnp.exp(jnp.clip(x, a_max=80.0))

@jit
def distance(si, sj):
    diff = jnp.abs(si - sj) + 1e-12
    return diff

@jit
def batch_stim_distances(s, all_sj):
    return vmap(distance, in_axes=(None, 0))(s, all_sj)


@jit
def n_by_m_stim_distances(all_si, all_sj):
    return vmap(batch_stim_distances, in_axes=(0, None))(all_si, all_sj)

@jit
def distances_and_betas(probe_s, all_sj, beta, beta_stim_arange):
    # beta is an array of shape (n_beta, ) where nbeta is beta_size*sim_space_dim
    # (so quite large, is the flatten array of betas in whatever dimension in sim space)
    # beta_stim_arange is an array of shape (n_beta, sim_space_dim)
    # with the stimulus values corresponding to each beta
    all_distances = batch_stim_distances(probe_s, all_sj)
    stim_to_beta_dist = n_by_m_stim_distances(all_sj, beta_stim_arange)
    beta_index = jnp.argmin(stim_to_beta_dist, axis=1)
    beta_per_sj = beta[beta_index]
    return all_distances, beta_per_sj

@jit
def gen_prob(probe_s, all_sj, closest_to_probe, beta, beta_s_range, noise):
    all_distances, beta_per_sj = distances_and_betas(probe_s, all_sj, beta, beta_s_range)
    min_dist = all_distances[jnp.argmax(closest_to_probe)]
    argmin_dist = jnp.argmax(closest_to_probe)
    numerator = safe_exp(-min_dist * beta_per_sj[argmin_dist]) + noise
    denominator = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta_per_sj))
    return numerator / denominator

@jit
def batch_probes_stimuli_gen_prob(probe_s_array, all_sj_array, closest_to_probe,
                                  beta, beta_s_range, noise):
    return vmap(gen_prob, in_axes=(0, 0, 0, None, None, None))(probe_s_array,
                                                               all_sj_array,
                                                               closest_to_probe,
                                                               beta, beta_s_range,
                                                               noise)

@jit
def batch_obs_stim_gen_prob(probe_o_array, all_oj_array, closest_to_probe, W, b,
                            beta, beta_s_range, noise):

    # Use these to reproduce original results
    # probe_s_array = batch_linear_encoder(probe_o_array, W, b)
    # all_sj_array = batch_stim_linear_encoder(all_oj_array, W, b)

    probe_s_array = batch_softplus_encoder(probe_o_array, W, b)
    all_sj_array = batch_stim_softplus_encoder(all_oj_array, W, b)
    batch_gen_prob = batch_probes_stimuli_gen_prob(probe_s_array,
                                                   all_sj_array,
                                                   closest_to_probe,
                                                   beta, beta_s_range, noise)
    return batch_gen_prob

@jit
def negative_log_likelihood(probe_o_array, all_oj_array, closest_to_probe, W, b,
                            beta, beta_s_range, noise):
    batch_gen_prob = batch_obs_stim_gen_prob(probe_o_array,
                                             all_oj_array, closest_to_probe, W, b,
                                             beta, beta_s_range, noise)
    return -jnp.mean(jnp.log(batch_gen_prob + 1e-10))


@jit
def all_gradients(probe_o_array, all_oj_array, closest_to_probe, W, b, beta, beta_s_range, noise):
    nll, all_grads = value_and_grad(negative_log_likelihood,
                                    argnums=(3, 4, 5))(probe_o_array,
                                                       all_oj_array,
                                                       closest_to_probe, W, b, beta,
                                                       beta_s_range, noise)
    W_grad, b_grad, beta_grad = all_grads
    return nll, W_grad, b_grad, beta_grad


@jit
def sofplus_encoder(x, W, b):
    return jnp.log1p(safe_exp(jnp.dot(W, x) + b) + 1)

@jit
def batch_softplus_encoder(x_batch, W, b):
    return vmap(sofplus_encoder, in_axes=(0, None, None))(x_batch, W, b)

@jit
def batch_stim_softplus_encoder(x_stim_batch, W, b):
    return vmap(batch_softplus_encoder, in_axes=(0, None, None))(x_stim_batch, W, b)

@jit
def linear_encoder(x, W, b):
    return W @ x + b

@jit
def batch_linear_encoder(x_batch, W, b):
    return vmap(linear_encoder, in_axes=(0, None, None))(x_batch, W, b)

@jit
def batch_stim_linear_encoder(x_stim_batch, W, b):
    return vmap(batch_linear_encoder, in_axes=(0, None, None))(x_stim_batch, W, b)

@jit
def linear_rescaling(x, new_min, new_max):
    x_new = new_min + (x - x.min()) * (new_max - new_min) / (x.max() - x.min() + 1e-10)
    return x_new

@jit
def all_feat_rescaling(x, new_min, new_max):
    return vmap(linear_rescaling, in_axes=(1, 0, 0))(x, new_min, new_max)


@jit
def gen_prob_scalar(probe_s, all_sj, closest_to_probe, beta, noise):
    all_distances = batch_stim_distances(probe_s, all_sj)
    argmin_dist = jnp.argmax(closest_to_probe)
    min_dist = all_distances[argmin_dist]
    numerator = safe_exp(-min_dist * beta) + noise
    denominator = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_scalar(probe_s_array, all_sj_array, closest_to_probe, beta, noise):
    return vmap(gen_prob_scalar, in_axes=(0, 0, 0, None, None))(
        probe_s_array, all_sj_array, closest_to_probe, beta, noise)


@jit
def batch_obs_stim_gen_prob_scalar(probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise):
    probe_s_array = batch_softplus_encoder(probe_o_array, W, b)
    all_sj_array = batch_stim_softplus_encoder(all_oj_array, W, b)
    return batch_gen_prob_scalar(probe_s_array, all_sj_array, closest_to_probe, beta, noise)

@jit
def negative_log_likelihood_scalar(probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise):
    batch_gp = batch_obs_stim_gen_prob_scalar(
        probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise)
    return -jnp.mean(jnp.log(batch_gp + 1e-10))

@jit
def W_b_gradients(probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise, activity_reg):
    def loss(W, b):
        probe_s = batch_softplus_encoder(probe_o_array, W, b)
        all_sj  = batch_stim_softplus_encoder(all_oj_array, W, b)
        batch_gp = batch_gen_prob_scalar(probe_s, all_sj, closest_to_probe, beta, noise)
        nll = -jnp.mean(jnp.log(batch_gp + 1e-10))
        return nll + activity_reg * (jnp.mean(probe_s ** 2) + jnp.mean(all_sj**2)), (nll, probe_s, all_sj)

    (total_loss, (nll, probe_s, all_sj)), (W_grad, b_grad) = value_and_grad(
        loss, argnums=(0, 1), has_aux=True)(W, b)
    return total_loss, W_grad, b_grad, nll, probe_s, all_sj
#
# @jit
# def all_iter_variables(probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise):
#     probe_s_array = batch_softplus_encoder(probe_o_array, W, b)
#     all_sj_array = batch_stim_softplus_encoder(all_oj_array, W, b)
#     batch_gp = batch_gen_prob_scalar(probe_s_array, all_sj_array, closest_to_probe, beta, noise)
#     nnl = -jnp.mean(jnp.log(batch_gp + 1e-10))

@jit
def adam_update(param, grad, m, v, t, lr, weight_reg):
    b1, b2, eps = 0.9, 0.999, 1e-8
    m_new   = b1 * m + (1 - b1) * grad
    v_new   = b2 * v + (1 - b2) * grad ** 2
    m_hat   = m_new / (1 - b1 ** t)
    v_hat   = v_new / (1 - b2 ** t)
    p_new   = param - lr * m_hat / (jnp.sqrt(v_hat) + eps) - weight_reg * param
    return p_new, m_new, v_new




@partial(jit, static_argnums=())
def periodic_distance(si, sj, period):
    diff = jnp.abs(si - sj)
    wrapped = jnp.minimum(diff, period - diff)
    return jnp.sqrt(jnp.sum(wrapped ** 2) + 1e-12)

def batch_stim_distances_periodic(s, all_sj, period):
    return vmap(periodic_distance, in_axes=(None, 0, None))(s, all_sj, period)

def gen_prob_scalar_periodic(probe_s, all_sj, closest_to_probe, beta, noise, period):
    all_distances = batch_stim_distances_periodic(probe_s, all_sj, period)
    argmin_dist = jnp.argmax(closest_to_probe)
    min_dist = all_distances[argmin_dist]
    numerator = safe_exp(-min_dist * beta) + noise
    denominator = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

def batch_gen_prob_scalar_periodic(probe_s_array, all_sj_array, closest_to_probe, beta, noise, period):
    return vmap(gen_prob_scalar_periodic, in_axes=(0, 0, 0, None, None, None))(
        probe_s_array, all_sj_array, closest_to_probe, beta, noise, period)


# ======================================================================
# Noisy distance variants: d = ||(si - sj) + xi||, xi ~ N(0, sigma^2 I)
# Noise is pre-sampled in numpy and passed in as `meas_noise`.
# ======================================================================

@jit
def noisy_distance(si, sj, xi):
    """||( si - sj ) + xi||"""
    diff = si - sj + xi
    return jnp.sqrt(jnp.sum(diff ** 2) + 1e-12)

@jit
def noisy_batch_stim_distances(probe_s, all_sj, meas_noise):
    """meas_noise : (n_objects, sim_dim)"""
    return vmap(noisy_distance, in_axes=(None, 0, 0))(probe_s, all_sj, meas_noise)

@jit
def noisy_gen_prob_scalar(probe_s, all_sj, closest_to_probe, beta, decision_noise, meas_noise):
    all_distances = noisy_batch_stim_distances(probe_s, all_sj, meas_noise)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist * beta) + decision_noise
    denominator   = decision_noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_noisy(probe_s_array, all_sj_array, closest_to_probe, beta, decision_noise, meas_noise):
    """meas_noise : (batch, n_objects, sim_dim)"""
    return vmap(noisy_gen_prob_scalar, in_axes=(0, 0, 0, None, None, 0))(
        probe_s_array, all_sj_array, closest_to_probe, beta, decision_noise, meas_noise)

@jit
def noisy_periodic_distance(si, sj, xi, period):
    """Periodic distance with additive noise on the raw difference."""
    raw_diff = si - sj + xi
    abs_diff = jnp.abs(raw_diff)
    wrapped  = jnp.minimum(abs_diff, period - abs_diff)
    return jnp.sqrt(jnp.sum(wrapped ** 2) + 1e-12)

@jit
def noisy_batch_stim_distances_periodic(probe_s, all_sj, meas_noise, period):
    return vmap(noisy_periodic_distance, in_axes=(None, 0, 0, None))(probe_s, all_sj, meas_noise, period)

@jit
def noisy_gen_prob_scalar_periodic(probe_s, all_sj, closest_to_probe, beta, decision_noise, period, meas_noise):
    all_distances = noisy_batch_stim_distances_periodic(probe_s, all_sj, meas_noise, period)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist * beta) + decision_noise
    denominator   = decision_noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_noisy_periodic(probe_s_array, all_sj_array, closest_to_probe, beta, decision_noise, period, meas_noise):
    """meas_noise : (batch, n_objects, sim_dim)"""
    return vmap(noisy_gen_prob_scalar_periodic, in_axes=(0, 0, 0, None, None, None, 0))(
        probe_s_array, all_sj_array, closest_to_probe, beta, decision_noise, period, meas_noise)


# ======================================================================
# Minkowski combination of two pre-computed feature distances
#   d = (d1^r + d2^r)^(1/r)
# Caller supplies d1 and d2 directly (no coordinate arrays needed).
# ======================================================================

@jit
def gen_prob_minkowski(d1, d2, closest_to_probe, r, beta, noise):
    """
    d1, d2          : (n_objects,) pre-computed distances per feature
    closest_to_probe: (n_objects,) one-hot
    """
    all_distances = (d1 ** r + d2 ** r) ** (1.0 / r)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist * beta) + noise
    denominator   = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_minkowski(d1_array, d2_array, closest_to_probe_array, r, beta, noise):
    """
    d1_array, d2_array          : (batch, n_objects)
    closest_to_probe_array      : (batch, n_objects) one-hot
    """
    return vmap(gen_prob_minkowski, in_axes=(0, 0, 0, None, None, None))(
        d1_array, d2_array, closest_to_probe_array, r, beta, noise)

@jit
def gen_prob_minkowski_periodic(d1, d2, closest_to_probe, r, beta, noise, period):
    """
    d1, d2 are raw absolute differences; wraps each with min(d, period-d)
    before combining via Minkowski.
    """
    d1_w = jnp.minimum(d1, period - d1)
    d2_w = jnp.minimum(d2, period - d2)
    all_distances = (d1_w ** r + d2_w ** r) ** (1.0 / r)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist * beta) + noise
    denominator   = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_minkowski_periodic(d1_array, d2_array, closest_to_probe_array, r, beta, noise, period):
    """
    d1_array, d2_array          : (batch, n_objects)
    closest_to_probe_array      : (batch, n_objects) one-hot
    """
    return vmap(gen_prob_minkowski_periodic, in_axes=(0, 0, 0, None, None, None, None))(
        d1_array, d2_array, closest_to_probe_array, r, beta, noise, period)


class FixedSimSpaceMinkowskiAgent:
    """
    Like FixedSimSpaceAgent but receives pre-computed per-feature distances
    and combines them via the Minkowski metric:

        d = (d1^r + d2^r)^(1/r)

    When period is set, d1 and d2 are treated as raw absolute differences and
    wrapped periodically (min(d, period-d)) before combining.

    Generalisation probability:
        P(j* | d) = (exp(-β·d_{j*}) + Δ) / (Σ_j exp(-β·d_j) + K·Δ)

    Required options fields
    -----------------------
    beta (or initial_beta) : fixed scalar decay rate
    decision_noise         : Δ, additive noise floor
    n_objects_per_trial    : K
    r                      : Minkowski exponent (default 2.0)
    period                 : wrap period for d1, d2 (None = no wrapping)
    seed                   : int
    """

    def __init__(self, options):
        self.default_options     = options
        self.beta                = float(getattr(options, 'beta', options.initial_beta))
        self.decision_noise      = options.decision_noise
        self.n_objects_per_trial = options.n_objects_per_trial
        self.r                   = float(getattr(options, 'r', 2.0))
        self.period              = getattr(options, 'period', None)
        self.print_attribute_shapes()

    def reset_parameters(self):
        self.__init__(self.default_options)

    def replace_attribute(self, attr_name, new_value):
        setattr(self, attr_name, new_value)

    def print_attribute_shapes(self):
        for name, value in vars(self).items():
            if hasattr(value, 'shape'):
                print(f"{name}: {value.shape}")
            elif isinstance(value, (int, float, complex, bool)):
                print(f"{name}: scalar ({type(value).__name__}) = {value}")
            else:
                print(f"{name}: {type(value).__name__}")

    def batch_gen_prob(self, d1_array, d2_array, closest_to_probe_array):
        """
        Parameters
        ----------
        d1_array               : (batch, n_objects)  raw differences along feature 1
        d2_array               : (batch, n_objects)  raw differences along feature 2
        closest_to_probe_array : (batch, n_objects)  one-hot

        Returns
        -------
        gen_prob : (batch,)
        """
        if self.period is not None:
            return batch_gen_prob_minkowski_periodic(
                d1_array, d2_array, closest_to_probe_array,
                self.r, self.beta, self.decision_noise, self.period)
        return batch_gen_prob_minkowski(
            d1_array, d2_array, closest_to_probe_array,
            self.r, self.beta, self.decision_noise)

    def negative_log_likelihood(self, d1_array, d2_array, closest_to_probe_array):
        gp = self.batch_gen_prob(d1_array, d2_array, closest_to_probe_array)
        return float(-jnp.mean(jnp.log(gp + 1e-10)))


# ======================================================================
# FixedLikelihoodMinkowskiAgent helpers
#
# Each dimension d contributes a likelihood:
#   L_d(x1, x2) = -log(exp(-beta_d * |x1_d - x2_d|) + delta_d)
#
# Per-dimension raw differences are optionally wrapped periodically:
#   if period_d[d] > 0:  dist_d = min(|diff_d|, period_d[d] - |diff_d|)
#   else:                dist_d = |diff_d|
#
# Joint Minkowski distance:
#   D(x1, x2) = ( sum_d (lambda_d * L_d)^r )^(1/r)
#
# Generalisation probability (no decision noise):
#   P = exp(-D(x_i, x_p)) / sum_j exp(-D(x_j, x_p))
# ======================================================================

@jit
def gen_prob_likelihood_minkowski(probe_s, all_sj, closest_to_probe, r, beta_d, delta_d, lambda_d, period_d, noise):
    """
    probe_s         : (n_dims,)
    all_sj          : (n_objects, n_dims)
    closest_to_probe: (n_objects,)         one-hot label
    beta_d          : (n_dims,)
    delta_d         : (n_dims,)
    lambda_d        : (n_dims,)
    period_d        : (n_dims,)  0 = non-periodic dimension
    noise           : scalar     additive decision noise in joint space
    """
    abs_diffs = jnp.abs(probe_s - all_sj)                                            # (n_objects, n_dims)
    wrapped   = jnp.where(period_d > 0,
                          jnp.minimum(abs_diffs, period_d - abs_diffs),
                          abs_diffs)                                                   # (n_objects, n_dims)
    L = -jnp.log(safe_exp(-beta_d * wrapped) + delta_d)                              # (n_objects, n_dims)
    all_distances = jnp.sum((lambda_d * L) ** r, axis=-1) ** (1.0 / r)              # (n_objects,)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist) + noise
    denominator   = jnp.sum(safe_exp(-all_distances)) + noise * len(all_distances)
    return numerator / denominator

@jit
def batch_gen_prob_likelihood_minkowski(probe_s_array, all_sj_array, closest_to_probe_array, r, beta_d, delta_d, lambda_d, period_d, noise):
    """
    probe_s_array          : (batch, n_dims)
    all_sj_array           : (batch, n_objects, n_dims)
    closest_to_probe_array : (batch, n_objects)
    """
    return vmap(gen_prob_likelihood_minkowski, in_axes=(0, 0, 0, None, None, None, None, None, None))(
        probe_s_array, all_sj_array, closest_to_probe_array, r, beta_d, delta_d, lambda_d, period_d, noise)


class FixedLikelihoodMinkowskiAgent:
    """
    Per-dimension likelihood agent with Minkowski combination.

    For each dimension d, a likelihood is computed from the coordinate difference:
        L_d(x1, x2) = -log(exp(-beta_d * dist_d(x1, x2)) + delta_d)

    where dist_d is the absolute difference, wrapped periodically if period_d[d] > 0:
        dist_d = min(|x1_d - x2_d|, period_d[d] - |x1_d - x2_d|)

    The joint distance is the weighted Minkowski norm of the per-dim likelihoods:
        D(x1, x2) = ( sum_d (lambda_d * L_d(x1, x2))^r )^(1/r)

    Generalisation probability (no additive noise floor):
        P(j* | probe) = exp(-D(x_{j*}, probe)) / sum_j exp(-D(x_j, probe))

    Required options fields
    -----------------------
    beta_d         : array-like (n_dims,)  per-dimension decay rates
    delta_d        : array-like (n_dims,)  per-dimension noise floors inside log
    lambda_d       : array-like (n_dims,)  per-dimension scaling weights
    period_d       : array-like (n_dims,)  wrap period per dim (0 = non-periodic)
    r              : float                 Minkowski exponent (default 2.0)
    decision_noise : float                 additive noise in joint space (default 0.0)
    seed           : int
    """

    def __init__(self, options):
        self.default_options  = options
        self.beta_d           = jnp.array(options.beta_d,   dtype=float)
        self.delta_d          = jnp.array(options.delta_d,  dtype=float)
        self.lambda_d         = jnp.array(options.lambda_d, dtype=float)
        self.period_d         = jnp.array(options.period_d, dtype=float)
        self.r                = float(getattr(options, 'r', 2.0))
        self.decision_noise   = float(getattr(options, 'decision_noise', 0.0))
        self.print_attribute_shapes()

    def reset_parameters(self):
        self.__init__(self.default_options)

    def replace_attribute(self, attr_name, new_value):
        setattr(self, attr_name, new_value)

    def print_attribute_shapes(self):
        for name, value in vars(self).items():
            if hasattr(value, 'shape'):
                print(f"{name}: {value.shape}")
            elif isinstance(value, (int, float, complex, bool)):
                print(f"{name}: scalar ({type(value).__name__}) = {value}")
            else:
                print(f"{name}: {type(value).__name__}")

    def batch_gen_prob(self, probe_s_array, all_sj_array, closest_to_probe_array):
        """
        Parameters
        ----------
        probe_s_array          : (batch, n_dims)
        all_sj_array           : (batch, n_objects, n_dims)
        closest_to_probe_array : (batch, n_objects)  one-hot labels

        Returns
        -------
        gen_prob : (batch,)
        """
        return batch_gen_prob_likelihood_minkowski(
            probe_s_array, all_sj_array, closest_to_probe_array,
            self.r, self.beta_d, self.delta_d, self.lambda_d, self.period_d, self.decision_noise)

    def negative_log_likelihood(self, probe_s_array, all_sj_array, closest_to_probe_array):
        gp = self.batch_gen_prob(probe_s_array, all_sj_array, closest_to_probe_array)
        return float(-jnp.mean(jnp.log(gp + 1e-10)))
