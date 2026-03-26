import jax.numpy as jnp
from jax import jit, vmap, value_and_grad
from functools import partial
from jax.scipy.signal import convolve
import numpy as np
import copy


class StimulusMatchingAgent(object):

    def __init__(self, options):
        self.default_options = options
        np.random.seed(options.seed)

        # Inference parameters
        self.decision_noise = options.decision_noise
        self.n_objects_per_trial = options.n_objects_per_trial
        self.betas_per_coord = options.betas_per_coord
        self.initial_beta = options.initial_beta
        self.stimulus_range = options.stimulus_range
        self.beta_tolerance = options.beta_tolerance
        self.beta_reg = options.beta_regularization

        # Encoder parameters
        self.W0 = options.encoder_weights  # shape (similarity_space_dim, obs_dim)
        self.b0 = options.encoder_bias  # shape (similarity_space_dim,)
        self.similarity_space_dim = self.W0.shape[0]
        self.encoding_func = batch_softplus_encoder  # function to encode observations into similarity space
        self.beta_learning_rate = options.beta_learning_rate
        self.W_b_learning_rate = options.W_b_learning_rate
        self.weight_reg = options.weight_reg

        # The ones we are iterating
        self.W = np.copy(self.W0)
        self.b = np.copy(self.b0)

        self._init_routine()

        self.print_attribute_shapes()

    def reset_parameters(self):
        self.__init__(self.default_options)

    def replace_attribute(self, attr_name, new_value):
        setattr(self, attr_name, new_value)
        self._init_routine()

    def _init_routine(self):
        self.generate_beta_coords()

    def print_attribute_shapes(self):
        """
        Print all attributes and their shapes for an object.
        Skips shape computation for scalars (int, float, etc.).
        """
        for name, value in vars(self).items():
            if hasattr(value, 'shape'):
                print(f"{name}: {value.shape}")
            elif isinstance(value, (int, float, complex, bool)):
                print(f"{name}: scalar ({type(value).__name__}) = {value}")
            else:
                print(f"{name}: {type(value).__name__}")


    def generate_beta_coords(self):
        all_coords_array = [np.linspace(self.stimulus_range[0],
                                        self.stimulus_range[1],
                                        self.betas_per_coord) for _ in range(self.similarity_space_dim)]
        self.beta_s_range = np.stack(np.meshgrid(*all_coords_array), axis=-1).reshape(-1, self.similarity_space_dim)
        self.beta = np.ones(shape=(self.beta_s_range.shape[0])) * self.initial_beta

    def encode(self, x):
        return batch_softplus_encoder(x, self.W, self.b)

    def many_stim_encode(self, x_stim_batch):
        return batch_stim_softplus_encoder(x_stim_batch, self.W, self.b)

    def get_beta_per_obs(self, sim_proj, custom_beta=None):
        # obs.shape = (batch_size, sim_space)
        if custom_beta is None:
            beta = self.beta
        stim_to_beta_dist = n_by_m_stim_distances(sim_proj, self.beta_s_range)
        beta_index = jnp.argmin(stim_to_beta_dist, axis=1)
        beta_per_sj = beta[beta_index]
        return np.array(beta_per_sj), np.array(beta_index)


    def batch_gen_prob(self, probe_o_array, all_oj_array, closest_to_probe_array):
        """
        :param probe_o_array: (batch, obs_dim)
        :param all_oj_array: (batch, n_objects_per_trial, obs_dim)
        :param closest_to_probe_array: (batch, n_objects_per_trial) one hot
        :return: gen_accuracy for each of the trial in the batch (batch,)
        """
        return batch_obs_stim_gen_prob(probe_o_array, all_oj_array,
                                       closest_to_probe_array,
                                       self.W, self.b, self.beta, self.beta_s_range,
                                       self.decision_noise)

    def update(self, probe_o_array, all_oj_array, closest_to_probe_array):
        nll, W_grad, b_grad, beta_grad = all_gradients(probe_o_array, all_oj_array,
                                                        closest_to_probe_array,
                                                        self.W, self.b, self.beta, self.beta_s_range,
                                                        self.decision_noise)
        self.W = self.W - self.W_b_learning_rate * W_grad - self.weight_reg * self.W
        self.b = self.b - self.W_b_learning_rate * b_grad - self.weight_reg * self.b
        # Regularize only betas where their gradients are non-zero
        # (so only the ones that are actually being used)
        beta_reg = self.beta_reg * (beta_grad != 0)
        self.beta = self.beta - self.beta_learning_rate * beta_grad - beta_reg * self.beta
        self.adjust_beta_range(probe_o_array)
        return nll, W_grad, b_grad, (beta_grad - beta_reg * self.beta)

    def compute_gradients (self, probe_o_array, all_oj_array, closest_to_probe_array):
        # If you want the gradients for a specific point, you probably
        # need to have that point as part of the stimuli in the batch with
        # randomized probe and the rest of the stimulus
        nll, W_grad, b_grad, beta_grad = all_gradients(probe_o_array, all_oj_array,
                                                        closest_to_probe_array,
                                                        self.W, self.b, self.beta, self.beta_s_range,
                                                        self.decision_noise)
        return nll, W_grad, b_grad, beta_grad

    def negative_log_likelihood(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return negative_log_likelihood(probe_o_array, all_oj_array, closest_to_probe_array,
                                       self.W, self.b, self.beta, self.beta_s_range,
                                       self.decision_noise)

    def adjust_beta_range(self, probe_o_array):
        s_o_sim_space = self.encode(probe_o_array)
        perf_feature_min = np.min(s_o_sim_space, axis=0)
        perf_feature_max = np.max(s_o_sim_space, axis=0)
        range_per_feature = np.abs(perf_feature_max - perf_feature_min)
        beta_range_min = perf_feature_min - self.beta_tolerance * range_per_feature
        beta_range_max = perf_feature_max + self.beta_tolerance * range_per_feature
        #print("#######")
        #print(beta_range_min, beta_range_max, self.beta_s_range.shape)
        beta_s_range = all_feat_rescaling(self.beta_s_range, beta_range_min, beta_range_max)
        self.beta_s_range = np.array(beta_s_range).T
        #print(np.min(self.beta_s_range, axis=0), np.max(self.beta_s_range, axis=0))
        #print("#######")

    def get_copy(self):
        return copy.deepcopy(self)

def safe_exp(x):
    # Clip x to avoid overflow (approx 88 for float32)
    return jnp.exp(jnp.clip(x, a_max=80.0))

@jit
def distance(si, sj):
    dist = jnp.linalg.norm(si - sj)
    return dist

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

##### Below is for legacy purposes but I'm not sure it works
#
# @jit
# def batch_nll(probe_s_array, all_sj_array, beta, beta_s_range, noise):
#     probs = batch_probes_stimuli_gen_prob(probe_s_array, all_sj_array, beta, beta_s_range, noise)
#     nll = -jnp.mean(jnp.log(probs + 1e-10))  # Adding a small constant to avoid log(0)
#     return nll
#
#
# @jit
# def many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise):
#     return vmap(lambda probe_s: gen_prob(probe_s, all_sj, beta, beta_s_range, noise))(probe_s_array)
#
# def get_closest_beta(stimulus, betas, beta_s_range):
#     idx = (jnp.abs(beta_s_range - stimulus)).argmin()
#     return betas[idx], idx
#
# def multiple_stim_closest_betas(stimuli, betas, beta_s_range):
#     return vmap(lambda s: get_closest_beta(s, betas, beta_s_range))(stimuli)
#
# @jit
# def available_information(prob, n_samples):
#     return prob*jnp.log2(n_samples*prob) + (1-prob)*jnp.log2(n_samples/(n_samples-1)*(1-prob))
#
# @partial(jit, static_argnums=0)
# def gaussian_kernel_1d(kernel_size: int, sigma: float):
#     radius = kernel_size // 2
#     x = jnp.arange(-radius, radius + 1)
#     kernel = jnp.exp(-0.5 * (x / sigma) ** 2)
#     return kernel / kernel.sum()
#
# @partial(jit, static_argnums=1)
# def gaussian_convolve_1d(signal: jnp.ndarray,
#                          kernel_size: int,
#                          sigma: float):
#     """
#     Convolve a 1D signal with a Gaussian kernel.
#
#     Args:
#         signal: shape (N,)
#         kernel_size: odd integer
#         sigma: standard deviation of the Gaussian
#         mode: 'same', 'valid', or 'full'
#
#     Returns:
#         Convolved signal
#     """
#     kernel = gaussian_kernel_1d(kernel_size, sigma)
#     return convolve(signal, kernel, mode="same")
#
# @jit
# def negative_log_likelihood(beta, all_sj, probe_s_array, noise, beta_s_range):
#     pred_probs = jnp.mean(many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise))
#     nll = -jnp.log(pred_probs + 1e-10)  # Adding a small constant to avoid log(0)
#     return nll
#
# @jit
# def beta_gradient(beta, all_sj, probe_s_array, noise, beta_s_range):
#     return value_and_grad(negative_log_likelihood, argnums=0)(beta, all_sj, probe_s_array, noise, beta_s_range)
#
# @partial(jit, static_argnums=-2)
# def smooth_beta_gradient(beta, all_sj, probe_s_array, noise, beta_s_range, kernel_size, kernel_sigma):
#     nll, gradients = value_and_grad(negative_log_likelihood, argnums=0)(beta, all_sj, probe_s_array, noise, beta_s_range)
#     smooth_gradients = gaussian_convolve_1d(gradients, kernel_size, kernel_sigma)
#     return nll, smooth_gradients
#
# @jit
# def relu_encoder(x, W, b):
#     return jnp.maximum(0, jnp.dot(W, x) + b)
#
# @jit
# def batch_relu_encoder(x_batch, W, b):
#     return vmap(relu_encoder, in_axes=(0, None, None))(x_batch, W, b)
#
# @jit
# def batch_stim_relu_encoder(x_batch, W, b):
#     return vmap(batch_relu_encoder, in_axes=(0, None, None))(x_batch, W, b)
#

#
# @jit
# def closest_entry(tensor, points):
#     """
#         Find the index of the closest entry in a tensor to each point.
#
#         Parameters:
#         -----------
#         tensor : jnp.ndarray
#             Shape: (M,) * N + (N,)
#             An N-dimensional grid where each cell stores an N-dim coordinate.
#         points : jnp.ndarray
#             Shape: (P, N)
#             P points in N-dimensional space.
#
#         Returns:
#         --------
#         indices : jnp.ndarray
#             Shape: (P, N)
#             The N-dimensional index into the tensor of the closest entry for each point.
#         """
#     N = points.shape[-1]
#     grid_shape = tensor.shape[:N]  # (M,) * N
#
#     # Flatten the grid from (M, M, ..., M, N) -> (M^N, N)
#     flat_tensor = tensor.reshape(-1, N)
#
#     def closest_for_one_point(point):
#         # point: (N,)
#         # Compute squared distances to all grid entries: (M^N,)
#         diffs = flat_tensor - point[None, :]  # (M^N, N)
#         sq_dists = jnp.sum(diffs ** 2, axis=-1)  # (M^N,)
#
#         # Flat index of the closest entry
#         flat_idx = jnp.argmin(sq_dists)  # scalar
#
#         # Convert flat index back to N-dim index
#         nd_idx = jnp.array(jnp.unravel_index(flat_idx, grid_shape))  # (N,)
#         return nd_idx
#
#     # vmap over the P points
#     indices = vmap(closest_for_one_point)(points)  # (P, N)
#     return indices