import jax.numpy as jnp
from jax import jit, vmap, value_and_grad
from functools import partial
import numpy as np
import pickle as pkl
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

    @staticmethod
    def _to_numpy(x):
        """Convert JAX arrays to numpy; leave everything else unchanged."""
        if hasattr(x, 'shape') and not isinstance(x, np.ndarray):
            return np.array(x)
        return x

    @staticmethod
    def _sanitize_options(options):
        """Return a deep copy of options with all JAX arrays converted to numpy."""
        opts = copy.deepcopy(options)
        for k, v in vars(opts).items():
            if hasattr(v, 'shape') and not isinstance(v, np.ndarray):
                setattr(opts, k, np.array(v))
        return opts

    def save(self, path):
        t = self._to_numpy
        state = {
            'class': self.__class__.__name__,
            'default_options': self._sanitize_options(self.default_options),
            'W': np.array(self.W),
            'b': np.array(self.b),
            'beta': t(self.beta),
        }
        if hasattr(self, 'beta_s_range'):
            state['beta_s_range'] = np.array(self.beta_s_range)
        if hasattr(self, 'adam_t'):
            state['use_adam_update'] = self.use_adam_update
            state['activity_reg'] = self.activity_reg
            state['adam_m_W'] = np.array(self.adam_m_W)
            state['adam_m_b'] = np.array(self.adam_m_b)
            state['adam_v_W'] = np.array(self.adam_v_W)
            state['adam_v_b'] = np.array(self.adam_v_b)
            state['adam_t'] = int(self.adam_t)
        with open(path, 'wb') as f:
            pkl.dump(state, f, protocol=pkl.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            state = pkl.load(f)
        agent = cls(state['default_options'])
        agent.W = np.array(state['W'])
        agent.b = np.array(state['b'])
        agent.beta = state['beta']
        if 'beta_s_range' in state:
            agent.beta_s_range = np.array(state['beta_s_range'])
        if 'adam_t' in state:
            agent.use_adam_update = state['use_adam_update']
            agent.activity_reg = state['activity_reg']
            agent.adam_m_W = np.array(state['adam_m_W'])
            agent.adam_m_b = np.array(state['adam_m_b'])
            agent.adam_v_W = np.array(state['adam_v_W'])
            agent.adam_v_b = np.array(state['adam_v_b'])
            agent.adam_t = int(state['adam_t'])
        return agent

def safe_exp(x):
    return jnp.exp(jnp.minimum(x, 80.0))

class SimSpaceAgent(StimulusMatchingAgent):
    """
    Simplified agent where beta is a scalar constant that uniformly scales
    distances in similarity space. Beta is never optimised — only the encoder
    weights W and b are learned.

    This removes the expensive spatial beta grid (betas_per_coord^sim_dim
    entries) and the nearest-neighbour lookup performed on every forward pass,
    making each update significantly cheaper than StimulusMatchingAgent.
    """

    def __init__(self, options):
        super().__init__(options)
        self.use_adam_update = options.use_adam_update
        self.activity_reg = options.activity_reg
        if self.use_adam_update:
            self.adam_m_W = np.zeros_like(self.W)
            self.adam_m_b = np.zeros_like(self.b)
            self.adam_v_W = np.zeros_like(self.W)
            self.adam_v_b = np.zeros_like(self.b)
            self.adam_t   = 0

    # ------------------------------------------------------------------
    # Override _init_routine to skip the spatial beta grid entirely
    # ------------------------------------------------------------------

    def _init_routine(self):
        self.beta = float(self.initial_beta)

    # ------------------------------------------------------------------
    # Overridden methods — delegate to scalar-beta functions below
    # ------------------------------------------------------------------

    def batch_gen_prob(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return batch_obs_stim_gen_prob_scalar(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise)

    def update(self, probe_o_array, all_oj_array, closest_to_probe_array):
        total_loss, W_grad, b_grad, nll, probe_s, all_sj = W_b_gradients(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.activity_reg)
        if self.use_adam_update:
            self.adam_t += 1
            self.W, self.adam_m_W, self.adam_v_W = adam_update(
                self.W, W_grad, self.adam_m_W, self.adam_v_W,
                self.adam_t, self.W_b_learning_rate, self.weight_reg)
            self.b, self.adam_m_b, self.adam_v_b = adam_update(
                self.b, b_grad, self.adam_m_b, self.adam_v_b,
                self.adam_t, self.W_b_learning_rate, self.weight_reg)
        else:
            self.W = self.W - self.W_b_learning_rate * W_grad - self.weight_reg * self.W
            self.b = self.b - self.W_b_learning_rate * b_grad - self.weight_reg * self.b
        return total_loss, nll, W_grad, b_grad, probe_s, all_sj

    def negative_log_likelihood(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return negative_log_likelihood_scalar(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise)

    def compute_gradients(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return W_b_gradients(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.activity_reg)



# ======================================================================
# Scalar-beta JAX functions (no spatial beta grid or lookup)
# ======================================================================

@jit
def distance(si, sj):
    diff = si - sj
    return jnp.sqrt(jnp.sum(diff ** 2) + 1e-12)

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


# ======================================================================
# Periodic (minimum-image) distance — JAX functions
# ======================================================================

@jit
def periodic_distance(si, sj, periods):
    """Minimum-image distance on a hyper-torus. period=0 → flat Euclidean for that dim."""
    diff    = jnp.abs(si - sj)
    wrapped = jnp.where(periods > 0, jnp.minimum(diff, periods - diff), diff)
    return jnp.sqrt(jnp.sum(wrapped ** 2) + 1e-12)

@jit
def batch_stim_distances_periodic(s, all_sj, periods):
    return vmap(periodic_distance, in_axes=(None, 0, None))(s, all_sj, periods)

@jit
def gen_prob_scalar_periodic(probe_s, all_sj, closest_to_probe, beta, noise, periods):
    all_distances = batch_stim_distances_periodic(probe_s, all_sj, periods)
    argmin_dist   = jnp.argmax(closest_to_probe)
    min_dist      = all_distances[argmin_dist]
    numerator     = safe_exp(-min_dist * beta) + noise
    denominator   = noise * len(all_distances) + jnp.sum(safe_exp(-all_distances * beta))
    return numerator / denominator

@jit
def batch_gen_prob_scalar_periodic(probe_s_array, all_sj_array, closest_to_probe,
                                   beta, noise, periods):
    return vmap(gen_prob_scalar_periodic, in_axes=(0, 0, 0, None, None, None))(
        probe_s_array, all_sj_array, closest_to_probe, beta, noise, periods)

@jit
def batch_obs_stim_gen_prob_scalar_periodic(probe_o_array, all_oj_array, closest_to_probe,
                                            W, b, beta, noise, periods):
    probe_s_array = batch_softplus_encoder(probe_o_array, W, b)
    all_sj_array  = batch_stim_softplus_encoder(all_oj_array, W, b)
    return batch_gen_prob_scalar_periodic(probe_s_array, all_sj_array, closest_to_probe,
                                         beta, noise, periods)

@jit
def negative_log_likelihood_scalar_periodic(probe_o_array, all_oj_array, closest_to_probe,
                                            W, b, beta, noise, periods):
    batch_gp = batch_obs_stim_gen_prob_scalar_periodic(
        probe_o_array, all_oj_array, closest_to_probe, W, b, beta, noise, periods)
    return -jnp.mean(jnp.log(batch_gp + 1e-10))

@jit
def W_b_gradients_periodic(probe_o_array, all_oj_array, closest_to_probe,
                           W, b, beta, noise, activity_reg, periods):
    def loss(W, b):
        probe_s  = batch_softplus_encoder(probe_o_array, W, b)
        all_sj   = batch_stim_softplus_encoder(all_oj_array, W, b)
        batch_gp = batch_gen_prob_scalar_periodic(probe_s, all_sj, closest_to_probe,
                                                  beta, noise, periods)
        nll = -jnp.mean(jnp.log(batch_gp + 1e-10))
        return nll + activity_reg * (jnp.mean(probe_s ** 2) + jnp.mean(all_sj ** 2)), \
               (nll, probe_s, all_sj)

    (total_loss, (nll, probe_s, all_sj)), (W_grad, b_grad) = value_and_grad(
        loss, argnums=(0, 1), has_aux=True)(W, b)
    return total_loss, W_grad, b_grad, nll, probe_s, all_sj


# ======================================================================
# PeriodicSimSpaceAgent
# ======================================================================

class PeriodicSimSpaceAgent(SimSpaceAgent):
    """
    SimSpaceAgent with a periodic (minimum-image) distance metric.

    Distances between encoded stimuli are computed on a hyper-torus: each
    similarity-space dimension has its own period so the agent folds that
    dimension correctly.  Gradient flow through the periodic distance is
    exact — no approximations.

    Additional option
    -----------------
    sim_space_periods : array-like, shape (similarity_space_dim,)
        Period for each encoder output dimension.
        Set a dimension's period to 0 to keep it flat (Euclidean).

    Example
    -------
    options.sim_space_periods = [2 * np.pi, 2 * np.pi]  # 2-D torus
    options.sim_space_periods = [2 * np.pi, 0]           # dim 0 periodic, dim 1 flat
    """

    def __init__(self, options):
        super().__init__(options)
        periods = getattr(options, 'sim_space_periods', None)
        if periods is None:
            raise ValueError(
                "options.sim_space_periods must be set — "
                "provide a period per similarity-space dimension (0 = flat/Euclidean)")
        self.periods = jnp.array(periods, dtype=float)
        assert self.periods.shape == (self.similarity_space_dim,), \
            f"sim_space_periods must have shape ({self.similarity_space_dim},)"

    def batch_gen_prob(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return batch_obs_stim_gen_prob_scalar_periodic(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.periods)

    def update(self, probe_o_array, all_oj_array, closest_to_probe_array):
        total_loss, W_grad, b_grad, nll, probe_s, all_sj = W_b_gradients_periodic(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.activity_reg, self.periods)
        if self.use_adam_update:
            self.adam_t += 1
            self.W, self.adam_m_W, self.adam_v_W = adam_update(
                self.W, W_grad, self.adam_m_W, self.adam_v_W,
                self.adam_t, self.W_b_learning_rate, self.weight_reg)
            self.b, self.adam_m_b, self.adam_v_b = adam_update(
                self.b, b_grad, self.adam_m_b, self.adam_v_b,
                self.adam_t, self.W_b_learning_rate, self.weight_reg)
        else:
            self.W = self.W - self.W_b_learning_rate * W_grad - self.weight_reg * self.W
            self.b = self.b - self.W_b_learning_rate * b_grad - self.weight_reg * self.b
        return total_loss, nll, W_grad, b_grad, probe_s, all_sj

    def negative_log_likelihood(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return negative_log_likelihood_scalar_periodic(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.periods)

    def compute_gradients(self, probe_o_array, all_oj_array, closest_to_probe_array):
        return W_b_gradients_periodic(
            probe_o_array, all_oj_array, closest_to_probe_array,
            self.W, self.b, self.beta, self.decision_noise, self.activity_reg, self.periods)

