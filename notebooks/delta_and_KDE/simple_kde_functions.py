import jax.numpy as jnp
from jax import vmap, value_and_grad, jit


@jit
def distance(si, sj, period=1.0):
    # shortest distance on a circular stimulus space of any period, saturates at period / 2
    diff = jnp.abs(si - sj) % period
    dist = jnp.minimum(diff, period - diff)
    return dist


# --- generalization model ---------------------------------------------------

@jit
def distances_and_betas(probe_s, all_sj, beta, beta_s_range, period=1.0):
    # beta is an array of shape (n_betas,) with one constant per stimulus value
    # beta_s_range is an array of shape (n_betas,) with the stimulus values corresponding to each beta
    all_distances = vmap(lambda sj: distance(probe_s, sj, period))(all_sj)  # shape (n_stimuli,)
    beta_per_sj = vmap(lambda sj: beta[jnp.argmin(jnp.abs(beta_s_range - sj))])(all_sj)  # shape (n_stimuli,)
    return all_distances, beta_per_sj

@jit
def gen_prob(probe_s, all_sj, beta, beta_s_range, noise, period=1.0):
    all_distances, beta_per_sj = distances_and_betas(probe_s, all_sj, beta, beta_s_range, period)
    min_dist = jnp.min(all_distances)
    argmin_dist = jnp.argmin(all_distances)
    numerator = jnp.exp(-min_dist * beta_per_sj[argmin_dist]) + noise
    denominator = noise * len(all_distances) + jnp.sum(jnp.exp(-all_distances * beta_per_sj))
    return numerator / denominator

@jit
def many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise, period=1.0):
    return vmap(lambda probe_s: gen_prob(probe_s, all_sj, beta, beta_s_range, noise, period))(probe_s_array)

@jit
def available_information(prob, n_samples):
    return prob*jnp.log2(n_samples*prob) + (1-prob)*jnp.log2(n_samples/(n_samples-1)*(1-prob))

@jit
def negative_log_likelihood(beta, all_sj, probe_s_array, noise, beta_s_range, period=1.0):
    pred_probs = many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise, period)
    nll = -jnp.mean(jnp.log(pred_probs + 1e-10))  # Adding a small constant to avoid log(0)
    return nll

@jit
def beta_gradient(beta, all_sj, probe_s_array, noise, beta_s_range, period=1.0):
    return value_and_grad(negative_log_likelihood, argnums=0)(beta, all_sj, probe_s_array, noise, beta_s_range, period)


# --- KDE --------------------------------------------------------------------

@jit
def kde_inference(x, datapoints, inverse_temp, noise=0.0, period=1.0):
    # KDE with exponential kernel with inverse temp, this functions return the probability of observing x given datapoints
    # the kernel is normalized over the periodic domain, where the distance saturates at period / 2:
    # int_circle exp(-inverse_temp * d) = 2 * (1 - exp(-inverse_temp * period / 2)) / inverse_temp
    # noise is the same flat offset as in gen_prob: added to every kernel and to the normalizer, which
    # mixes the KDE with the uniform density (lapse rate noise * period / (norm + noise * period))
    all_distances = distance(jnp.expand_dims(x, -1), datapoints, period)  # shape (..., n_datapoints)
    half_range = inverse_temp * period / 2.0
    # norm = period * (1 - exp(-half_range)) / half_range, with the flat (inverse_temp -> 0) limit
    # taken from the Taylor expansion so the density stays finite and differentiable at zero
    safe_half_range = jnp.where(jnp.abs(half_range) > 1e-4, half_range, 1.0)
    norm = period * jnp.where(jnp.abs(half_range) > 1e-4,
                              -jnp.expm1(-safe_half_range) / safe_half_range,
                              1.0 - half_range / 2.0)
    kernels = (jnp.exp(-inverse_temp * all_distances) + noise) / (norm + noise * period)
    return jnp.mean(kernels, axis=-1)

@jit
def kde_nll(x, datapoints, inverse_temp, noise=0.0, period=1.0):
    # nll of kde, basically the negative log likelihood mean for all of the points in kde_inference that returns the probability
    probs = kde_inference(x, datapoints, inverse_temp, noise, period)
    return -jnp.mean(jnp.log(probs + 1e-10))  # Adding a small constant to avoid log(0)

@jit
def inverse_tem_grad(x, datapoints, inverse_temp, noise=0.0, period=1.0):
    # to update the inv temp using grad descent on nll
    return value_and_grad(kde_nll, argnums=2)(x, datapoints, inverse_temp, noise, period)
