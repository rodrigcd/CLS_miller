import jax.numpy as jnp


@jit
def distance(si, sj):
    stacked_dist = jnp.stack([jnp.abs(si - sj),
                              jnp.abs(si - sj - 1),
                              jnp.abs(si - sj + 1)], axis=0)
    dist = jnp.min(stacked_dist, axis=0)  # Circular distance
    return dist#jnp.sin(dist*jnp.pi)**2  # Dist

@jit
def distances_and_betas(probe_s, all_sj, beta, beta_s_range):
    # beta is an array of shape (n_betas,) with one constant per stimulus value
    # beta_s_range is an array of shape (n_betas,) with the stimulus values corresponding to each beta
    all_distances = vmap(lambda sj: distance(probe_s, sj))(all_sj)  # shape (n_stimuli,)
    beta_per_sj = vmap(lambda sj: beta[jnp.argmin(jnp.abs(beta_s_range - sj))])(all_sj)  # shape (n_stimuli,)
    return all_distances, beta_per_sj

@jit
def gen_prob(probe_s, all_sj, beta, beta_s_range, noise):
    all_distances, beta_per_sj = distances_and_betas(probe_s, all_sj, beta, beta_s_range)
    min_dist = jnp.min(all_distances)
    argmin_dist = jnp.argmin(all_distances)
    numerator = jnp.exp(-min_dist * beta_per_sj[argmin_dist]) + noise
    denominator = noise * len(all_distances) + jnp.sum(jnp.exp(-all_distances * beta_per_sj))
    return numerator / denominator

@jit
def many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise):
    return vmap(lambda probe_s: gen_prob(probe_s, all_sj, beta, beta_s_range, noise))(probe_s_array)

def get_closest_beta(stimulus, betas, beta_s_range):
    idx = (jnp.abs(beta_s_range - stimulus)).argmin()
    return betas[idx], idx

def multiple_stim_closest_betas(stimuli, betas, beta_s_range):
    return vmap(lambda s: get_closest_beta(s, betas, beta_s_range))(stimuli)

@jit
def available_information(prob, n_samples):
    return prob*jnp.log2(n_samples*prob) + (1-prob)*jnp.log2(n_samples/(n_samples-1)*(1-prob))


@jit
def negative_log_likelihood(beta, all_sj, probe_s_array, noise, beta_s_range):
    pred_probs = jnp.mean(many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise))
    nll = -jnp.log(pred_probs + 1e-10)  # Adding a small constant to avoid log(0)
    return nll

@jit
def beta_gradient(beta, all_sj, probe_s_array, noise, beta_s_range):
    return value_and_grad(negative_log_likelihood, argnums=0)(beta, all_sj, probe_s_array, noise, beta_s_range)