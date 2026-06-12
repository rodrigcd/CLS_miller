import numpy as np
from clsm.data_generation import TorusDataset, UniformNDDataset


# ──────────────────────────────────────────────────────────────────────────────
# Shared mixin — uniform-region oversampling logic
# ──────────────────────────────────────────────────────────────────────────────

class _UniformMixin:
    """
    Mixin that adds flat uniform regions on top of the base uniform distribution.

    Each region is an axis-aligned box in latent space defined by [low, high]
    per relevant dimension.  A fraction of each batch is drawn from these
    regions, creating higher density there.

    Subclasses must call `self._read_uniform_options(options)` before
    `super().__init__()` and `self._finalize_uniforms()` after it.

    Shared parameters (set via options)
    ------------------------------------
    uniform_ranges : array-like, shape (n_regions, relevant_features, 2)
        Each entry [i, d, :] = [low, high] for region i along dimension d.
        Shorthand: (n_regions, 2) is accepted when relevant_features == 1.
        Default: one region spanning [0, torus_period] on every dimension.
    uniform_weights : array-like, shape (n_regions,)
        Relative sampling weight per region (normalised internally).
        Default: equal weight across regions.
    uniform_fraction : float in [0, 1]
        Fraction of each batch drawn from the uniform regions; rest is the
        base uniform distribution.
        Default: 0.5.
    apply_to : {'probe', 'stimuli', 'both'}
        Which trial component uses the non-uniform distribution.
        Default: 'both'.
    """

    def _read_uniform_options(self, options):
        self._raw_uniform_ranges  = getattr(options, 'uniform_ranges',  None)
        self._raw_uniform_weights = getattr(options, 'uniform_weights', None)
        self.uniform_fraction     = float(getattr(options, 'uniform_fraction', 0.5))
        self.apply_to             = getattr(options, 'apply_to', 'both')
        assert self.apply_to in ('probe', 'stimuli', 'both'), \
            "apply_to must be 'probe', 'stimuli', or 'both'"

    def _finalize_uniforms(self):
        """Resolve defaults once relevant_features and torus_period are known."""
        n_rel = self.relevant_features
        T     = self.torus_period

        if self._raw_uniform_ranges is None:
            # Default: one region covering the full latent space
            self.uniform_ranges = np.array([[[0.0, T]] * n_rel], dtype=float)
        else:
            ranges = np.asarray(self._raw_uniform_ranges, dtype=float)
            # Allow (n_regions, 2) shorthand when relevant_features == 1
            if ranges.ndim == 2 and n_rel == 1:
                ranges = ranges[:, np.newaxis, :]   # → (n_regions, 1, 2)
            assert ranges.ndim == 3 and ranges.shape[1] == n_rel and ranges.shape[2] == 2, \
                f"uniform_ranges must have shape (n_regions, {n_rel}, 2)"
            assert np.all(ranges[..., 0] < ranges[..., 1]), \
                "uniform_ranges: every low must be strictly less than its high"
            self.uniform_ranges = ranges

        n_regions = len(self.uniform_ranges)

        if self._raw_uniform_weights is None:
            self.uniform_weights = np.ones(n_regions) / n_regions
        else:
            w = np.asarray(self._raw_uniform_weights, dtype=float)
            assert len(w) == n_regions, \
                "uniform_weights length must match number of uniform regions"
            self.uniform_weights = w / w.sum()

    def _draw_uniform_rel(self, batch_size):
        """Sample relevant-feature coordinates from the uniform-region mixture."""
        n_regions = len(self.uniform_weights)
        chosen    = np.random.choice(n_regions, size=batch_size, p=self.uniform_weights)
        lows      = self.uniform_ranges[chosen, :, 0]   # (batch_size, relevant_features)
        highs     = self.uniform_ranges[chosen, :, 1]   # (batch_size, relevant_features)
        u         = np.random.uniform(0.0, 1.0, size=(batch_size, self.relevant_features))
        return lows + u * (highs - lows)

    def generate_mixed_samples(self, batch_size):
        """Blend base-uniform and region-uniform samples at the configured uniform_fraction."""
        if batch_size == 0:
            return np.empty((0, self.n_latent_dim))
        n_region = int(batch_size * self.uniform_fraction)
        n_base   = batch_size - n_region
        parts = []
        if n_region > 0:
            parts.append(self.generate_uniform_region_samples(n_region))
        if n_base > 0:
            parts.append(self.generate_latent_samples(n_base))
        samples = np.vstack(parts)
        idx = np.random.permutation(batch_size)
        return samples[idx]

    def _build_latent_batch(self, batch_size, probe_sampler, stim_sampler):
        """Core batch construction shared by both subclasses."""
        do_outlier_trial = np.random.rand(batch_size) < self.proportion_of_outlier_trials
        outlier_probes, outlier_stim = self.generate_outlier_samples(np.sum(do_outlier_trial))

        probes = probe_sampler(batch_size)
        stims  = np.stack([stim_sampler(batch_size)
                           for _ in range(self.obj_per_trial)], axis=1)

        all_probes, all_stims = [], []
        out_index = 0
        for i, do_out in enumerate(do_outlier_trial):
            if do_out:
                out_stim    = outlier_stim[out_index, :][np.newaxis, :]
                normal_stim = stims[i, 1:, :]
                all_probes.append(outlier_probes[out_index, :])
                all_stims.append(np.concatenate([out_stim, normal_stim], axis=0))
                out_index += 1
            else:
                all_probes.append(probes[i])
                all_stims.append(stims[i])

        return np.stack(all_probes, axis=0), np.stack(all_stims, axis=0)


# ──────────────────────────────────────────────────────────────────────────────
# NonUniformTorusDataset — periodic (wrapped) boundaries
# ──────────────────────────────────────────────────────────────────────────────

class NonUniformTorusDataset(_UniformMixin, TorusDataset):
    """
    TorusDataset with flat uniform regions added on top of the base distribution.

    Region samples are wrapped on the torus (% torus_period) so they respect
    the periodic boundary.  Seam oversampling is preserved.

    Example
    -------
    # 1-D torus: oversample two arcs, [0.5, 1.5] and [4.0, 5.0]
    options.uniform_ranges   = [[0.5, 1.5], [4.0, 5.0]]   # shape (2,) shorthand for 1-D
    options.uniform_weights  = [0.7, 0.3]
    options.uniform_fraction = 0.6
    """

    def __init__(self, options, torus_period=2 * np.pi):
        self._read_uniform_options(options)
        super().__init__(options, torus_period)
        self._finalize_uniforms()

    def generate_uniform_region_samples(self, batch_size):
        if batch_size == 0:
            return np.empty((0, self.n_latent_dim))
        samples = self._draw_uniform_rel(batch_size) % self.torus_period
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(samples)
            samples = np.hstack((samples, extra_feats))
        return samples

    def sample_latent_batch(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size

        probe_sampler = (self.generate_mixed_samples
                         if self.apply_to in ('probe', 'both')
                         else self.generate_latent_samples)
        stim_sampler  = (self.generate_mixed_samples
                         if self.apply_to in ('stimuli', 'both')
                         else self.generate_latent_samples)

        if self.oversample_seam:
            n_seam   = int(batch_size * self.seam_fraction)
            n_normal = batch_size - n_seam
            seam_probe, seam_stim = self._generate_seam_samples(n_seam)
        else:
            n_normal   = batch_size
            seam_probe = None

        probe, stim = self._build_latent_batch(n_normal, probe_sampler, stim_sampler)

        if self.oversample_seam and n_seam > 0:
            probe = np.concatenate([probe, seam_probe], axis=0)
            stim  = np.concatenate([stim,  seam_stim],  axis=0)
            idx   = np.random.permutation(batch_size)
            probe, stim = probe[idx], stim[idx]

        return probe, stim


# ──────────────────────────────────────────────────────────────────────────────
# NonUniformNDDataset — flat (non-periodic) Euclidean space
# ──────────────────────────────────────────────────────────────────────────────

class NonUniformNDDataset(_UniformMixin, UniformNDDataset):
    """
    UniformNDDataset with flat uniform regions added on top of the base distribution.

    Region samples are clipped to [0, torus_period] (flat space, no wrapping).
    Distances use plain Euclidean distance (inherited from UniformNDDataset).

    Example
    -------
    # 2-D flat space: oversample one rectangular region
    options.uniform_ranges   = [[[1.0, 2.0], [3.0, 4.0]]]  # shape (1, 2, 2)
    options.uniform_fraction = 0.5
    """

    def __init__(self, options, torus_period=2 * np.pi):
        self._read_uniform_options(options)
        super().__init__(options, torus_period)
        self._finalize_uniforms()

    def generate_uniform_region_samples(self, batch_size):
        if batch_size == 0:
            return np.empty((0, self.n_latent_dim))
        samples = np.clip(self._draw_uniform_rel(batch_size), 0.0, self.torus_period)
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(samples)
            samples = np.hstack((samples, extra_feats))
        return samples

    def sample_latent_batch(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size

        probe_sampler = (self.generate_mixed_samples
                         if self.apply_to in ('probe', 'both')
                         else self.generate_latent_samples)
        stim_sampler  = (self.generate_mixed_samples
                         if self.apply_to in ('stimuli', 'both')
                         else self.generate_latent_samples)

        return self._build_latent_batch(batch_size, probe_sampler, stim_sampler)
