import jax.numpy as jnp
from jax import jit, vmap
from functools import partial


# ======================================================================
# JAX primitives — all jitted
# ======================================================================

@jit
def _safe_exp(x):
    return jnp.exp(jnp.clip(x, a_max=80.0))


@jit
def periodic_distance_1d(si, sj, period):
    """Circular distance between two scalars on a ring of given period."""
    d = jnp.abs(si - sj)
    return jnp.minimum(d, period - d)


@jit
def periodic_distances_1d(si, all_sj, period):
    """Distances from scalar si to every element of all_sj (periodic)."""
    return vmap(partial(periodic_distance_1d, period=period), in_axes=(None, 0))(si, all_sj)


@jit
def id_prob_1d(si, all_stimulus, beta, noise, period):
    """
    Identification probability for stimulus si.

      P(id | si) = (1 + noise) / (N * noise + sum_j exp(-beta * d(si, sj)))

    The self-similarity exp(-0) = 1 is naturally included in the sum.
    """
    all_dists = periodic_distances_1d(si, all_stimulus, period)
    numerator = 1.0 + noise
    denominator = noise * all_stimulus.shape[0] + jnp.sum(_safe_exp(-beta * all_dists))
    return numerator / denominator


@jit
def gen_prob_1d(probe, all_stimulus, beta, noise, period):
    """
    Generalization probability for a probe stimulus.

      P(gen | probe) = (exp(-beta * d_min) + noise) /
                       (N * noise + sum_j exp(-beta * d(probe, sj)))
    """
    all_dists = periodic_distances_1d(probe, all_stimulus, period)
    d_min = jnp.min(all_dists)
    numerator = _safe_exp(-beta * d_min) + noise
    denominator = noise * all_stimulus.shape[0] + jnp.sum(_safe_exp(-beta * all_dists))
    return numerator / denominator


@jit
def average_id_prob_1d(all_stimulus, beta, noise, period):
    """Mean identification probability averaged over all_stimulus."""
    all_probs = vmap(id_prob_1d, in_axes=(0, None, None, None, None))(
        all_stimulus, all_stimulus, beta, noise, period)
    return jnp.mean(all_probs)


@jit
def average_gen_prob_1d(gen_stim, all_stimulus, beta, noise, period):
    """Mean generalization probability averaged over gen_stim probes."""
    all_probs = vmap(gen_prob_1d, in_axes=(0, None, None, None, None))(
        gen_stim, all_stimulus, beta, noise, period)
    return jnp.mean(all_probs)


# ======================================================================
# Composed 2-agent JAX functions
# ======================================================================

@jit
def gen_prob_1d_given_idx(probe, all_stimulus, closest_idx, beta, noise, period):
    """
    Gen prob for a stimulus whose index is given externally (not argmin in this dimension).
    Useful when the closest stimulus is determined by a composed-space metric.
    """
    all_dists = periodic_distances_1d(probe, all_stimulus, period)
    d_label   = all_dists[closest_idx]
    numerator   = _safe_exp(-beta * d_label) + noise
    denominator = noise * all_stimulus.shape[0] + jnp.sum(_safe_exp(-beta * all_dists))
    return numerator / denominator


@jit
def _composed_gen_prob_given_label_single(probe, all_stimulus, closest_idx,
                                          beta1, noise1, period1,
                                          beta2, noise2, period2):
    """
    Composed gen prob for the stimulus identified by closest_idx in the composed space.
      probe       : shape (2,)
      all_stimulus: shape (N, 2)
      closest_idx : scalar int — index from the composed-space label
    """
    p1 = gen_prob_1d_given_idx(probe[0], all_stimulus[:, 0], closest_idx, beta1, noise1, period1)
    p2 = gen_prob_1d_given_idx(probe[1], all_stimulus[:, 1], closest_idx, beta2, noise2, period2)
    return p1 + p2 - p1 * p2


@jit
def batch_composed_gen_prob_given_label(probe_batch, stim_batch, one_hot,
                                        beta1, noise1, period1,
                                        beta2, noise2, period2):
    """
    Composed gen prob for the composed-space closest stimulus (from one_hot label).
      probe_batch: (batch_size, 2)
      stim_batch : (batch_size, N, 2)
      one_hot    : (batch_size, N)
    Returns (batch_size,).
    """
    closest_indices = jnp.argmax(one_hot, axis=-1)   # (batch_size,)
    return vmap(_composed_gen_prob_given_label_single,
                in_axes=(0, 0, 0, None, None, None, None, None, None))(
        probe_batch, stim_batch, closest_indices,
        beta1, noise1, period1, beta2, noise2, period2)


@jit
def batch_gen_prob_given_label(probe_samples, stim_samples, one_hot, beta, noise, period):
    """
    Gen prob for the composed-space closest stimulus, evaluated per dimension.
      probe_samples: (batch_size,)
      stim_samples : (batch_size, N)
      one_hot      : (batch_size, N)
    Returns (batch_size,).
    """
    closest_indices = jnp.argmax(one_hot, axis=-1)
    return vmap(gen_prob_1d_given_idx, in_axes=(0, 0, 0, None, None, None))(
        probe_samples, stim_samples, closest_indices, beta, noise, period)


@jit
def id_prob_1d_given_idx(all_stimulus, closest_idx, beta, noise, period):
    """Id prob for the stimulus at closest_idx (its self-identification probability)."""
    si = all_stimulus[closest_idx]
    return id_prob_1d(si, all_stimulus, beta, noise, period)


@jit
def _composed_id_prob_given_label_single(all_stimulus, closest_idx,
                                         beta1, noise1, period1,
                                         beta2, noise2, period2):
    """
    Composed id prob for the stimulus identified by closest_idx.
      all_stimulus: shape (N, 2)
      closest_idx : scalar int
    """
    id1 = id_prob_1d_given_idx(all_stimulus[:, 0], closest_idx, beta1, noise1, period1)
    id2 = id_prob_1d_given_idx(all_stimulus[:, 1], closest_idx, beta2, noise2, period2)
    return id1 + id2 - id1 * id2


@jit
def batch_composed_id_prob_given_label(stim_batch, one_hot,
                                       beta1, noise1, period1,
                                       beta2, noise2, period2):
    """
    Composed id prob for the composed-space closest stimulus (from one_hot label).
      stim_batch: (batch_size, N, 2)
      one_hot   : (batch_size, N)
    Returns (batch_size,).
    """
    closest_indices = jnp.argmax(one_hot, axis=-1)
    return vmap(_composed_id_prob_given_label_single,
                in_axes=(0, 0, None, None, None, None, None, None))(
        stim_batch, closest_indices,
        beta1, noise1, period1, beta2, noise2, period2)


@jit
def batch_id_prob_given_label(stim_samples, one_hot, beta, noise, period):
    """
    Id prob for the composed-space closest stimulus, per dimension.
      stim_samples: (batch_size, N)
      one_hot     : (batch_size, N)
    Returns (batch_size,).
    """
    closest_indices = jnp.argmax(one_hot, axis=-1)
    return vmap(id_prob_1d_given_idx, in_axes=(0, 0, None, None, None))(
        stim_samples, closest_indices, beta, noise, period)


@jit
def _composed_id_prob_single(all_stimulus, beta1, noise1, period1, beta2, noise2, period2):
    """
    Composed id prob for one trial's stimulus set.
      all_stimulus: shape (N, 2)
    Each agent averages id prob over its own dimension, then:
      id_composed = id1 + id2 - id1 * id2
    """
    id1 = average_id_prob_1d(all_stimulus[:, 0], beta1, noise1, period1)
    id2 = average_id_prob_1d(all_stimulus[:, 1], beta2, noise2, period2)
    return id1 + id2 - id1 * id2


@jit
def batch_composed_id_prob_1d(stim_batch, beta1, noise1, period1, beta2, noise2, period2):
    """
    Composed id prob for a full batch.
      stim_batch: shape (batch_size, n_objects_per_trial, 2)
    Returns shape (batch_size,).
    """
    return vmap(_composed_id_prob_single, in_axes=(0, None, None, None, None, None, None))(
        stim_batch, beta1, noise1, period1, beta2, noise2, period2)


@jit
def _composed_gen_prob_single(probe, all_stimulus, beta1, noise1, period1, beta2, noise2, period2):
    """
    Composed gen prob for one trial.
      probe       : shape (2,)
      all_stimulus: shape (N, 2)
    Each agent evaluates its own dimension independently, then:
      p_composed = p1 + p2 - p1 * p2  (probabilistic OR)
    """
    p1 = gen_prob_1d(probe[0], all_stimulus[:, 0], beta1, noise1, period1)
    p2 = gen_prob_1d(probe[1], all_stimulus[:, 1], beta2, noise2, period2)
    return p1 + p2 - p1 * p2


@jit
def batch_composed_gen_prob_1d(probe_batch, stim_batch, beta1, noise1, period1, beta2, noise2, period2):
    """
    Composed gen prob for a full batch (output of Composed1D.sample_batch).
      probe_batch: shape (batch_size, 2)
      stim_batch : shape (batch_size, n_objects_per_trial, 2)
    Returns shape (batch_size,).
    """
    return vmap(_composed_gen_prob_single, in_axes=(0, 0, None, None, None, None, None, None))(
        probe_batch, stim_batch, beta1, noise1, period1, beta2, noise2, period2)


# ======================================================================
# Agent class
# ======================================================================

class SimpleAgent1D(object):
    """
    Simple 1D agent based on Shepard's identification/generalization model.

    Works directly in raw 1D stimulus space — no encoder, no learning.
    Distances are measured periodically on a ring of a given period.

    Parameters
    ----------
    options : Options
        Required: beta, decision_noise.
        Optional: period (defaults to 1.0).
    """

    def __init__(self, options):
        self.beta = float(options.beta)
        self.decision_noise = float(options.decision_noise)
        self.period = float(getattr(options, 'period', 1.0))

    def average_id_prob(self, all_stimulus):
        """Mean identification probability. all_stimulus: array of shape (N,)."""
        s = jnp.asarray(all_stimulus)
        return float(average_id_prob_1d(s, self.beta, self.decision_noise, self.period))

    def average_gen_prob(self, all_stimulus, gen_stim):
        """Mean generalization probability over gen_stim probes."""
        s = jnp.asarray(all_stimulus)
        g = jnp.asarray(gen_stim)
        return float(average_gen_prob_1d(g, s, self.beta, self.decision_noise, self.period))

    def batch_gen_prob(self, probe_samples, stim_samples):
        """
        Per-trial gen prob when each trial has its own stimulus set.

        Parameters
        ----------
        probe_samples : array, shape (batch_size,)
        stim_samples  : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        p = jnp.asarray(probe_samples)
        s = jnp.asarray(stim_samples)
        return vmap(gen_prob_1d, in_axes=(0, 0, None, None, None))(
            p, s, self.beta, self.decision_noise, self.period)

    def batch_id_prob(self, stim_samples):
        """
        Per-trial average identification prob when each trial has its own stimulus set.

        For each trial the id prob is averaged over all stimuli in that trial's set.

        Parameters
        ----------
        stim_samples : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        s = jnp.asarray(stim_samples)
        return vmap(average_id_prob_1d, in_axes=(0, None, None, None))(
            s, self.beta, self.decision_noise, self.period)

    def batch_gen_prob_given_label(self, probe_samples, stim_samples, one_hot):
        """
        Gen prob for the stimulus identified by the composed-space one_hot label.

        Parameters
        ----------
        probe_samples : array, shape (batch_size,)
        stim_samples  : array, shape (batch_size, n_objects_per_trial)
        one_hot       : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        p = jnp.asarray(probe_samples)
        s = jnp.asarray(stim_samples)
        h = jnp.asarray(one_hot)
        return batch_gen_prob_given_label(p, s, h, self.beta, self.decision_noise, self.period)

    def batch_id_prob_given_label(self, stim_samples, one_hot):
        """
        Id prob for the stimulus identified by the composed-space one_hot label.

        Parameters
        ----------
        stim_samples : array, shape (batch_size, n_objects_per_trial)
        one_hot      : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        s = jnp.asarray(stim_samples)
        h = jnp.asarray(one_hot)
        return batch_id_prob_given_label(s, h, self.beta, self.decision_noise, self.period)


class ComposedAgent1D(object):
    """
    Composes two SimpleAgent1D instances over a 2D periodic stimulus space.

    Probes and stimuli are expected in the format produced by Composed1D:
      probe_samples : (batch_size, 2)
      stim_samples  : (batch_size, n_objects_per_trial, 2)

    Agent1 operates on dimension 0, agent2 on dimension 1. Each finds its own
    closest stimulus independently within its dimension. The composed
    generalization probability is:
      p_composed = p1 + p2 - p1 * p2  (probabilistic OR)

    Parameters
    ----------
    agent1, agent2 : SimpleAgent1D
    """

    def __init__(self, agent1, agent2):
        self.agent1 = agent1
        self.agent2 = agent2

    def batch_gen_prob(self, probe_samples, stim_samples):
        """
        Parameters
        ----------
        probe_samples : array, shape (batch_size, 2)
        stim_samples  : array, shape (batch_size, n_objects_per_trial, 2)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        p = jnp.asarray(probe_samples)
        s = jnp.asarray(stim_samples)
        return batch_composed_gen_prob_1d(
            p, s,
            self.agent1.beta, self.agent1.decision_noise, self.agent1.period,
            self.agent2.beta, self.agent2.decision_noise, self.agent2.period)

    def average_gen_prob(self, probe_samples, stim_samples):
        """Mean composed gen prob over a batch."""
        return float(jnp.mean(self.batch_gen_prob(probe_samples, stim_samples)))

    def batch_id_prob(self, stim_samples):
        """
        Per-trial composed id prob.

        Parameters
        ----------
        stim_samples : array, shape (batch_size, n_objects_per_trial, 2)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        s = jnp.asarray(stim_samples)
        return batch_composed_id_prob_1d(
            s,
            self.agent1.beta, self.agent1.decision_noise, self.agent1.period,
            self.agent2.beta, self.agent2.decision_noise, self.agent2.period)

    def batch_gen_prob_given_label(self, probe_samples, stim_samples, one_hot):
        """
        Composed gen prob for the stimulus closest in the composed space (from one_hot label).

        Parameters
        ----------
        probe_samples : array, shape (batch_size, 2)
        stim_samples  : array, shape (batch_size, n_objects_per_trial, 2)
        one_hot       : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        p = jnp.asarray(probe_samples)
        s = jnp.asarray(stim_samples)
        h = jnp.asarray(one_hot)
        return batch_composed_gen_prob_given_label(
            p, s, h,
            self.agent1.beta, self.agent1.decision_noise, self.agent1.period,
            self.agent2.beta, self.agent2.decision_noise, self.agent2.period)

    def batch_id_prob_given_label(self, stim_samples, one_hot):
        """
        Composed id prob for the stimulus closest in the composed space (from one_hot label).

        Parameters
        ----------
        stim_samples : array, shape (batch_size, n_objects_per_trial, 2)
        one_hot      : array, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        probs : jnp array, shape (batch_size,)
        """
        s = jnp.asarray(stim_samples)
        h = jnp.asarray(one_hot)
        return batch_composed_id_prob_given_label(
            s, h,
            self.agent1.beta, self.agent1.decision_noise, self.agent1.period,
            self.agent2.beta, self.agent2.decision_noise, self.agent2.period)


