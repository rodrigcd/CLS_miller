import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import jax.numpy as jnp
from jax import vmap, jit


class LatentFeatureDataset(object):

    def __init__(self, options):
        self.default_options = options
        self.seed = options.seed
        np.random.seed(self.seed)

        # Relevant feature space parameters
        self.n_latent_dim = options.n_latent_dim
        self.relevant_features = options.relevant_features
        self.single_feature_var = options.single_feature_var
        self.pairs_of_feature_cov = options.pairs_of_feature_cov
        self.feature_lim_tol = options.feature_lim_tolerance
        self.use_hypersphere = options.use_hypersphere

        # Extra feature space parameters
        self.extra_features = options.extra_features
        self.extra_features_map_size = options.extra_features_map_size
        self.noise_map_correlation = options.noise_map_correlation
        self.extra_feature_variance = options.extra_feature_variance
        if self.extra_features > 0:
            self.noise_structure_dim = np.ones(self.relevant_features) * self.extra_features_map_size
            self.noise_structure_dim = self.noise_structure_dim.astype(int)

        # Observation space parameters
        self.obs_dim = options.obs_dim
        self.decoder_func = batch_tanh_decoder#batch_relu_decoder##batch_relu_decoder#options.decoder_func
        self.decoder_weights = options.decoder_weights
        self.decoder_bias = options.decoder_bias

        # Outlier parameters
        self.n_high_freq_objects = options.n_high_freq_objects
        self.high_freq_objects_spread = options.high_freq_objects_spread
        self.proportion_of_outlier_trials = options.proportion_of_outlier_trials

        # Dataset parameters
        self.dataset_size = options.dataset_size
        self.batch_size = options.batch_size
        self.obj_per_trial = options.objects_per_trial

        # Buffer parameters
        self.use_buffer = getattr(options, 'use_buffer', False)
        self.buffer_size = getattr(options, 'buffer_size', 100)
        self.buffer_replace = getattr(options, 'buffer_replace', True)

        self._init_routine()

    def reset_parameters(self):
        self.__init__(self.default_options)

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

    def replace_attribute(self, attr_name, new_value):
        setattr(self, attr_name, new_value)
        self._init_routine()

    def _init_routine(self):
        self.initialize_data_structure()
        self.set_outlier_centroids()
        if self.use_buffer:
            self._fill_buffer()

    def initialize_data_structure(self):
        self.rel_feat_cov = create_covariance_matrix(self.relevant_features,
                                                     self.single_feature_var, self.pairs_of_feature_cov)
        self.extra_features_map = []
        if self.extra_features > 0:
            for i in range(self.extra_features):
                noise_map = smooth_nd_noise(ndim=self.relevant_features,
                                            dim_size=self.noise_structure_dim,
                                            noise_correlation=self.noise_map_correlation,
                                            variance=self.extra_feature_variance,)
                self.extra_features_map.append(noise_map)

    def set_outlier_centroids(self):
        """
        Generate random centroids for high-frequency outlier objects.

        Returns
        -------
        centroids : ndarray
            Centroids of outlier objects, shape (n_high_freq_objects, relevant_features).
        """
        self.outlier_centroids = np.random.uniform(
            low=-self.feature_lim_tol,
            high=self.feature_lim_tol,
            size=(self.n_high_freq_objects, self.relevant_features),
        )

    def map_to_extra_features(self, P):
        """
        Map points P to extra features using the precomputed noise maps.

        Parameters
        ----------
        P : ndarray
            Points to map, shape (p, relevant_features).

        Returns
        -------
        extra_feats : ndarray
            Mapped extra features, shape (p, extra_features).
        """
        if self.extra_features == 0:
            return np.empty((P.shape[0], 0))

        extra_feats = np.zeros((P.shape[0], self.extra_features))
        for i in range(self.extra_features):
            limits = [(-self.feature_lim_tol, self.feature_lim_tol) for _ in range(self.relevant_features)]
            # print(P.shape)
            extra_feats[:, i] = interpolate_nd_noise(
                noise=self.extra_features_map[i],
                limits=limits,
                P=P,
            )
        return extra_feats

    def generate_latent_samples(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        """
        Generate a batch of latent features.

        Returns
        -------
        latent_batch : ndarray
            Batch of latent features, shape (batch_size, n_latent_dim).
        """
        latent_samples = np.random.multivariate_normal(
            mean=np.zeros(self.relevant_features),
            cov=self.rel_feat_cov,
            size=batch_size,
        )

        if self.use_hypersphere:
            latent_samples = latent_samples/np.linalg.norm(latent_samples, axis=-1)[:, np.newaxis]

        latent_samples = np.clip(latent_samples,
                                 a_min=-self.feature_lim_tol,
                                 a_max=self.feature_lim_tol)
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(latent_samples)
            latent_samples = np.hstack((latent_samples, extra_feats))
        return latent_samples

    def generate_outlier_samples(self, n_samples):
        """
        Generate outlier latent features.

        Parameters
        ----------
        n_samples : int
            Number of outlier samples to generate.

        Returns
        -------
        chosen_centroids : ndarray
            Centroids chosen for the outlier samples, shape (n_samples,
            relevant_features).
        outlier_samples : ndarray
            Outlier latent features, shape (n_samples, n_latent_dim).
        """
        if n_samples == 0:
            return np.empty((0, self.relevant_features)), np.empty((0, self.n_latent_dim))
        chosen_centroids = self.outlier_centroids[
            np.random.choice(self.n_high_freq_objects, size=n_samples)
        ]
        noise1 = np.random.normal(
            loc=0.0,
            scale=self.high_freq_objects_spread,
            size=(n_samples, self.relevant_features),
        )
        noise2 = np.random.normal(
            loc=0.0,
            scale=self.high_freq_objects_spread,
            size=(n_samples, self.relevant_features),
        )
        outlier_samples = chosen_centroids + noise1
        chosen_centroids = chosen_centroids + noise2
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(outlier_samples)
            outlier_samples = np.hstack((outlier_samples, extra_feats))
            centroids_extra_feats = self.map_to_extra_features(chosen_centroids)
            chosen_centroids = np.hstack((chosen_centroids, centroids_extra_feats))
        return chosen_centroids, outlier_samples

    def _fill_buffer(self):
        self._buffer = self.generate_latent_samples(batch_size=self.buffer_size)

    def _sample_latent_batch_from_buffer(self, batch_size):
        n_per_trial = self.obj_per_trial + 1
        if self.buffer_replace:
            indices = np.random.randint(0, self.buffer_size, size=(batch_size, n_per_trial))
        else:
            indices = np.stack([
                np.random.choice(self.buffer_size, size=n_per_trial, replace=False)
                for _ in range(batch_size)
            ])
        latent_features_probe = self._buffer[indices[:, 0]]
        latent_features_stim = self._buffer[indices[:, 1:]]
        return latent_features_probe, latent_features_stim

    def sample_latent_batch(self, batch_size=None):
        """
        Generate a batch of latent features.

        Returns
        -------
        latent_features_probe : ndarray
            Corresponding latent features, shape (batch_size, n_latent_dim).
        latent_features_stim : ndarray
            Corresponding latent features for stimulus, shape (batch_size,
            objects_per_trial, n_latent_dim).
        """
        if batch_size is None:
            batch_size = self.batch_size
        if self.use_buffer:
            return self._sample_latent_batch_from_buffer(batch_size)
        # Generate outlier samples to be injected in normal batches
        do_outlier_trial = np.random.rand(batch_size) < self.proportion_of_outlier_trials
        outlier_probes, outlier_stim = self.generate_outlier_samples(np.sum(do_outlier_trial))
        normal_latent_samples = []
        for i in range(self.obj_per_trial+1):
            normal_latent_samples.append(self.generate_latent_samples(batch_size=batch_size))
        normal_latent_samples = np.stack(normal_latent_samples, axis=1)

        all_probes = []
        all_stims = []
        out_index = 0
        for i, do_out_trial in enumerate(do_outlier_trial):
            if do_out_trial:
                probe = outlier_probes[out_index, :]
                out_stim = outlier_stim[out_index, :][np.newaxis, :]
                normal_stim = normal_latent_samples[i, 2:, :]
                stim = np.concatenate((out_stim, normal_stim), axis=0)
                all_probes.append(probe)
                all_stims.append(stim)
                out_index += 1
            else:
                probe = normal_latent_samples[i, 0, :]
                stim = normal_latent_samples[i, 1:, :]
                all_probes.append(probe)
                all_stims.append(stim)

        latent_features_probe = np.stack(all_probes, axis=0)
        latent_features_stim = np.stack(all_stims, axis=0)
        return latent_features_probe, latent_features_stim

    def sample_batch(self, batch_size=None):
        """
        Generate a batch of observations in observation space.

        Returns
        -------
        observations_probe : ndarray
            Observations for probe, shape (batch_size, obs_dim).
        observations_stim : ndarray
            Observations for stimulus, shape (batch_size, objects_per_trial,
            obs_dim).
        latent_features_probe : ndarray
            Corresponding latent features, shape (batch_size, n_latent_dim).
        latent_features_stim : ndarray
            Corresponding latent features for stimulus, shape (batch_size,
            objects_per_trial, n_latent_dim).
        closest_stim_to_probe : ndarray one hot
            One hot encoding of the closest stimulus to the probe in latent
            space, shape (batch_size, objects_per_trial).
        """
        if batch_size is None:
            batch_size = self.batch_size
        latent_features_probe, latent_features_stim = self.sample_latent_batch(batch_size=batch_size)

        closest_stim_to_probe_one_hot = self.compute_closest_stimulus(latent_features_probe, latent_features_stim)

        observations_probe = self.latent_to_observation(latent_features_probe)
        bsize, nobj, nlatent = latent_features_stim.shape
        observations_stim = self.latent_to_observation(
            latent_features_stim.reshape((bsize * nobj, nlatent))
        ).reshape((bsize, nobj, self.obs_dim))
        return (np.array(observations_probe),
                np.array(observations_stim),
                latent_features_probe,
                latent_features_stim,
                closest_stim_to_probe_one_hot)

    def compute_closest_stimulus(self, latent_features_probe, latent_features_stim):
        prob_to_stim_dist = np.linalg.norm(
            latent_features_probe[:, np.newaxis, :] - latent_features_stim,
            axis=-1,
        )
        batch_size = latent_features_probe.shape[0]
        closest_stim_to_probe = np.argmin(prob_to_stim_dist, axis=-1)
        closest_stim_to_probe_one_hot = np.zeros((batch_size, self.obj_per_trial))
        closest_stim_to_probe_one_hot[np.arange(batch_size), closest_stim_to_probe] = 1
        return closest_stim_to_probe_one_hot

    def sample_uniform_latent(self, points_per_dim=100):
        """
        Sample points uniformly in the latent space.

        Parameters
        ----------
        points_per_dim : int
            Number of points to sample per dimension.

        Returns
        -------
        latent_points : ndarray
            Uniformly sampled points in latent space, shape (points_per_dim^n_latent_dim, n_latent_dim).
        """
        axes = [
            np.linspace(-self.feature_lim_tol, self.feature_lim_tol, points_per_dim)
            for _ in range(self.n_latent_dim)
        ]
        mesh = np.meshgrid(*axes)
        latent_points = np.stack(mesh, axis=-1).reshape(-1, self.n_latent_dim)
        observations = self.latent_to_observation(latent_points)
        return latent_points, observations

    def latent_to_observation(self, latent_features):
        """
        Map latent features to observation space using the decoder function.

        Parameters
        ----------
        latent_features : ndarray
            Latent features, shape (batch_size, n_latent_dim).

        Returns
        -------
        observations : ndarray
            Observations in observation space, shape (batch_size, obs_dim).
        """
        observations = self.decoder_func(
            latent_features,
            self.decoder_weights,
            self.decoder_bias,
        )
        return observations


class TorusDataset(LatentFeatureDataset):
    """
    Dataset on an N-dimensional torus. Each dimension is periodic with period
    `torus_period` (default 2π). Coordinates live in [0, torus_period).

    Inherits all structure from LatentFeatureDataset; overrides sampling and
    distance methods to respect the periodic topology.

    Notes
    -----
    Currently samples uniformly on all dimensions. Future extension: pass a
    covariance matrix (`pairs_of_feature_cov`) to use correlated von Mises
    distributions per pair of dimensions.
    """

    def __init__(self, options, torus_period=2 * np.pi):
        # Must be set before super().__init__() because _init_routine ->
        # set_outlier_centroids is called inside the parent constructor.
        self.torus_period    = torus_period
        self.oversample_seam = getattr(options, 'oversample_seam', False)
        self.seam_fraction   = getattr(options, 'seam_fraction',   0.3)
        self.seam_width      = getattr(options, 'seam_width',      0.5)
        # Per-dimension radii for scaled distance; set before super().__init__()
        # so that relevant_features is available when dim_radii is finalised.
        self._raw_dim_radii  = getattr(options, 'dim_radii', None)
        self.minkowski_r     = getattr(options, 'minkowski_r', 2)
        # Must be set before super().__init__() so _fill_buffer can read it.
        self.buffer_grid     = getattr(options, 'buffer_grid', False)
        super().__init__(options)
        # Finalise dim_radii now that relevant_features is known.
        if self._raw_dim_radii is None:
            self.dim_radii = np.ones(self.relevant_features)
        else:
            self.dim_radii = np.asarray(self._raw_dim_radii, dtype=float)

    # ------------------------------------------------------------------
    # Overridden initialisation helpers
    # ------------------------------------------------------------------

    def set_outlier_centroids(self):
        self.outlier_centroids = np.random.uniform(
            low=0.0,
            high=self.torus_period,
            size=(self.n_high_freq_objects, self.relevant_features),
        )

    # ------------------------------------------------------------------
    # Overridden sampling methods
    # ------------------------------------------------------------------

    def generate_latent_samples(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        # Uniform sampling on each periodic dimension
        latent_samples = np.random.uniform(
            low=0.0,
            high=self.torus_period,
            size=(batch_size, self.relevant_features),
        )
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(latent_samples)
            latent_samples = np.hstack((latent_samples, extra_feats))
        return latent_samples

    def _fill_buffer(self):
        if not self.buffer_grid:
            super()._fill_buffer()
            return
        # Build an equally-spaced grid in [0, torus_period)^relevant_features.
        # n_per_dim is chosen so that n_per_dim^relevant_features ≈ buffer_size.
        n_per_dim = round(self.buffer_size ** (1.0 / self.relevant_features))
        axis = np.linspace(0.0, self.torus_period, n_per_dim, endpoint=False)
        grid_points = np.stack(
            np.meshgrid(*[axis] * self.relevant_features, indexing='ij'), axis=-1
        ).reshape(-1, self.relevant_features)
        self.buffer_size = len(grid_points)   # update to actual count
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(grid_points)
            grid_points = np.hstack([grid_points, extra_feats])
        self._buffer = grid_points

    def generate_outlier_samples(self, n_samples):
        if n_samples == 0:
            return np.empty((0, self.relevant_features)), np.empty((0, self.n_latent_dim))
        chosen_centroids = self.outlier_centroids[
            np.random.choice(self.n_high_freq_objects, size=n_samples)
        ]
        noise1 = np.random.normal(
            loc=0.0,
            scale=self.high_freq_objects_spread,
            size=(n_samples, self.relevant_features),
        )
        noise2 = np.random.normal(
            loc=0.0,
            scale=self.high_freq_objects_spread,
            size=(n_samples, self.relevant_features),
        )
        # Wrap around the torus
        outlier_samples = (chosen_centroids + noise1) % self.torus_period
        chosen_centroids = (chosen_centroids + noise2) % self.torus_period
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(outlier_samples)
            outlier_samples = np.hstack((outlier_samples, extra_feats))
            centroids_extra_feats = self.map_to_extra_features(chosen_centroids)
            chosen_centroids = np.hstack((chosen_centroids, centroids_extra_feats))
        return chosen_centroids, outlier_samples

    def initialize_data_structure(self):
        # Build noise maps via parent, then store per-map (min, max) for
        # normalising interpolated values into [0, torus_period).
        super().initialize_data_structure()
        self.extra_features_map_range = [
            (m.min(), m.max()) for m in self.extra_features_map
        ]

    def map_to_extra_features(self, P):
        if self.extra_features == 0:
            return np.empty((P.shape[0], 0))
        extra_feats = np.zeros((P.shape[0], self.extra_features))
        for i in range(self.extra_features):
            limits = [(0.0, self.torus_period) for _ in range(self.relevant_features)]
            raw = interpolate_nd_noise(
                noise=self.extra_features_map[i],
                limits=limits,
                P=P,
            )
            # Normalise raw noise values to [0, torus_period) using the
            # global min/max of the map, then wrap to keep them on the torus.
            lo, hi = self.extra_features_map_range[i]
            extra_feats[:, i] = ((raw - lo) / (hi - lo) * self.torus_period) % self.torus_period
        return extra_feats

    # ------------------------------------------------------------------
    # Seam-oversampling helpers
    # ------------------------------------------------------------------

    def _generate_seam_samples(self, batch_size):
        """
        Generate trials where the probe is near the seam (0 / torus_period
        boundary) and one planted stimulus is on the opposite side, so the
        correct answer requires crossing the seam.

        Returns
        -------
        probe_lat : ndarray, shape (batch_size, n_latent_dim)
        stim_lat  : ndarray, shape (batch_size, obj_per_trial, n_latent_dim)
        """
        T   = self.torus_period
        n_rel = self.relevant_features

        # For each trial, randomly pick which dimensions are near a seam.
        # Each dimension independently with prob 0.5, but at least one per trial.
        at_seam = np.random.rand(batch_size, n_rel) < 0.5          # (B, rel)
        no_seam_rows = ~at_seam.any(axis=1)
        if no_seam_rows.any():
            fallback = np.random.randint(0, n_rel, size=no_seam_rows.sum())
            at_seam[no_seam_rows, fallback] = True

        # For seam dims: probe near 0 or T (independently per dim).
        near_zero    = np.random.rand(batch_size, n_rel) < 0.5     # (B, rel)
        probe_offset = np.random.uniform(0, self.seam_width, size=(batch_size, n_rel))
        probe_seam   = np.where(near_zero, probe_offset, T - probe_offset)
        # For non-seam dims: uniform.
        probe_uniform = np.random.uniform(0, T, size=(batch_size, n_rel))
        probe_rel     = np.where(at_seam, probe_seam, probe_uniform)  # (B, rel)

        # Planted stimulus: opposite seam side for seam dims, uniform for the rest.
        plant_offset   = np.random.uniform(0, self.seam_width, size=(batch_size, n_rel))
        planted_seam   = np.where(near_zero, T - plant_offset, plant_offset)
        planted_uniform = np.random.uniform(0, T, size=(batch_size, n_rel))
        planted_rel    = np.where(at_seam, planted_seam, planted_uniform)  # (B, rel)

        # Remaining stimuli: uniform across the whole period
        rest_rel = np.random.uniform(0, T,
                                     size=(batch_size,
                                           self.obj_per_trial - 1,
                                           n_rel))

        stim_rel = np.concatenate(
            [planted_rel[:, np.newaxis, :], rest_rel], axis=1)  # (B, obj, rel)

        # Append extra features if present
        if self.extra_features > 0:
            probe_extra = self.map_to_extra_features(probe_rel)
            probe_lat   = np.hstack([probe_rel, probe_extra])

            stim_lat_list = []
            for j in range(self.obj_per_trial):
                sj_extra = self.map_to_extra_features(stim_rel[:, j, :])
                stim_lat_list.append(np.hstack([stim_rel[:, j, :], sj_extra]))
            stim_lat = np.stack(stim_lat_list, axis=1)
        else:
            probe_lat = probe_rel
            stim_lat  = stim_rel

        return probe_lat, stim_lat

    def sample_latent_batch(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size

        if self.use_buffer:
            return self._sample_latent_batch_from_buffer(batch_size)

        if not self.oversample_seam:
            return super().sample_latent_batch(batch_size)

        n_seam   = int(batch_size * self.seam_fraction)
        n_normal = batch_size - n_seam

        seam_probe, seam_stim = self._generate_seam_samples(n_seam)

        if n_normal > 0:
            norm_probe, norm_stim = super().sample_latent_batch(n_normal)
            probe = np.concatenate([norm_probe, seam_probe], axis=0)
            stim  = np.concatenate([norm_stim,  seam_stim],  axis=0)
        else:
            probe = seam_probe
            stim  = seam_stim

        # Shuffle so seam trials are not always at the end of the batch
        idx = np.random.permutation(batch_size)
        return probe[idx], stim[idx]

    # ------------------------------------------------------------------
    # Overridden distance / geometry methods
    # ------------------------------------------------------------------

    def compute_closest_stimulus(self, latent_features_probe, latent_features_stim):
        # Use all latent dimensions (consistent with LatentFeatureDataset),
        # wrapping every dimension toroidally and scaling by dim_radii.
        diff = latent_features_probe[:, np.newaxis, :] - latent_features_stim
        diff = (diff + self.torus_period / 2) % self.torus_period - self.torus_period / 2
        # Scale each relevant dimension by its radius; extra features use radius 1.
        n_rel = self.relevant_features
        scale = np.ones(diff.shape[-1])
        scale[:n_rel] = self.dim_radii
        diff = diff * scale
        r = self.minkowski_r
        prob_to_stim_dist = np.sum(np.abs(diff) ** r, axis=-1) ** (1.0 / r)
        batch_size = latent_features_probe.shape[0]
        closest_stim_to_probe = np.argmin(prob_to_stim_dist, axis=-1)
        closest_stim_to_probe_one_hot = np.zeros((batch_size, self.obj_per_trial))
        closest_stim_to_probe_one_hot[np.arange(batch_size), closest_stim_to_probe] = 1
        return closest_stim_to_probe_one_hot

    def latent_to_3d(self, latent_points):
        """
        Map 2-D torus latent coordinates to 3-D Euclidean space.

        Requires exactly 2 relevant features (φ, θ) and 2 dim_radii (R, r):
          x = (R + r·cos θ)·cos φ
          y = (R + r·cos θ)·sin φ
          z =  r·sin θ

        Parameters
        ----------
        latent_points : ndarray, shape (N, 2)  — columns are (φ, θ) in [0, 2π).

        Returns
        -------
        xyz : ndarray, shape (N, 3)
        """
        if self.relevant_features != 2:
            raise ValueError("latent_to_3d requires exactly 2 relevant features.")
        phi = latent_points[:, 0]
        theta = latent_points[:, 1]
        R, r = self.dim_radii[0], self.dim_radii[1]
        x = (R + r * np.cos(theta)) * np.cos(phi)
        y = (R + r * np.cos(theta)) * np.sin(phi)
        z = r * np.sin(theta)
        return np.stack([x, y, z], axis=-1)

    def sample_uniform_latent(self, points_per_dim=100):
        axes = [
            np.linspace(0.0, self.torus_period, points_per_dim, endpoint=False)
            for _ in range(self.n_latent_dim)
        ]
        mesh = np.meshgrid(*axes)
        latent_points = np.stack(mesh, axis=-1).reshape(-1, self.n_latent_dim)
        observations = self.latent_to_observation(latent_points)
        return latent_points, observations


class PeriodicDataset1D(object):
    """
    Simple 1D periodic stimulus dataset.

    Stimuli are scalars sampled uniformly from [0, period). Distances are
    measured on a ring so that the far right and far left of the range are
    adjacent. The label returned by sample_batch is a one-hot vector indicating
    which of the trial stimuli is closest to the probe under periodic distance.

    Parameters
    ----------
    options : Options
        Required: seed, period, n_objects_per_trial, batch_size.
    """

    def __init__(self, options):
        self.default_options = options
        self.seed = options.seed
        np.random.seed(self.seed)
        self.period = float(options.period)
        self.obj_per_trial = options.n_objects_per_trial
        self.batch_size = options.batch_size

        self.use_buffer = getattr(options, 'use_buffer', False)
        self.buffer_size = getattr(options, 'buffer_size', 100)
        self.buffer_replace = getattr(options, 'buffer_replace', True)
        if self.use_buffer:
            self._fill_buffer()

    def _fill_buffer(self):
        self._buffer = np.random.uniform(0.0, self.period, size=(self.buffer_size,))

    def reset_parameters(self):
        self.__init__(self.default_options)

    def _periodic_dist(self, probe, stim):
        """Periodic distance between probe (N,) and stim (N, K) arrays."""
        d = np.abs(probe[:, np.newaxis] - stim)           # (N, K)
        return np.minimum(d, self.period - d)              # (N, K)

    def compute_closest_stimulus(self, probe_samples, stim_samples):
        """
        Parameters
        ----------
        probe_samples : ndarray, shape (batch_size,)
        stim_samples  : ndarray, shape (batch_size, n_objects_per_trial)

        Returns
        -------
        one_hot : ndarray, shape (batch_size, n_objects_per_trial)
        """
        dist = self._periodic_dist(probe_samples, stim_samples)  # (N, K)
        closest = np.argmin(dist, axis=-1)                        # (N,)
        batch_size = probe_samples.shape[0]
        one_hot = np.zeros((batch_size, self.obj_per_trial))
        one_hot[np.arange(batch_size), closest] = 1.0
        return one_hot

    def sample_batch(self, batch_size=None):
        """
        Sample a batch of 1D periodic trials.

        Returns
        -------
        probe_samples : ndarray, shape (batch_size,)
            Probe stimulus values in [0, period).
        stim_samples : ndarray, shape (batch_size, n_objects_per_trial)
            Stimulus set values in [0, period).
        closest_stim_to_probe_one_hot : ndarray, shape (batch_size, n_objects_per_trial)
            One-hot label of the stimulus closest to the probe under periodic distance.
        """
        if batch_size is None:
            batch_size = self.batch_size
        if self.use_buffer:
            n_per_trial = self.obj_per_trial + 1
            if self.buffer_replace:
                indices = np.random.randint(0, self.buffer_size, size=(batch_size, n_per_trial))
            else:
                indices = np.stack([
                    np.random.choice(self.buffer_size, size=n_per_trial, replace=False)
                    for _ in range(batch_size)
                ])
            probe_samples = self._buffer[indices[:, 0]]
            stim_samples = self._buffer[indices[:, 1:]]
            one_hot = self.compute_closest_stimulus(probe_samples, stim_samples)
            return probe_samples, stim_samples, one_hot
        probe_samples = np.random.uniform(0.0, self.period, size=(batch_size,))
        stim_samples = np.random.uniform(0.0, self.period, size=(batch_size, self.obj_per_trial))
        one_hot = self.compute_closest_stimulus(probe_samples, stim_samples)
        return probe_samples, stim_samples, one_hot


class Composed1D(object):
    """
    Composed multi-dimensional periodic dataset built from N PeriodicDataset1D instances.

    Each sub-dataset contributes one dimension. Probes and stimuli become
    vectors of length N. The closest-stimulus label is computed in the combined
    space using a selectable distance measure.

    Parameters
    ----------
    datasets : list of PeriodicDataset1D
        One dataset per dimension. All must share the same n_objects_per_trial.
    distance : {'squared', 'min'}
        How to aggregate per-dimension periodic distances when finding the
        closest stimulus:
          'squared' — sum of squared periodic distances across dimensions
                      (periodic Euclidean squared distance).
          'min'     — minimum periodic distance across dimensions
                      (closest dimension wins).
    """

    def __init__(self, datasets, distance='squared'):
        assert len(datasets) >= 1, "Need at least one dataset."
        obj_per_trial = datasets[0].obj_per_trial
        assert all(ds.obj_per_trial == obj_per_trial for ds in datasets), \
            "All datasets must have the same n_objects_per_trial."
        assert distance in ('squared', 'min'), \
            "distance must be 'squared' or 'min'."

        self.datasets = datasets
        self.n_dims = len(datasets)
        self.obj_per_trial = obj_per_trial
        self.batch_size = datasets[0].batch_size
        self.distance = distance
        # Period per dimension, shape (n_dims,)
        self._periods = np.array([ds.period for ds in datasets])

    def _periodic_dist_per_dim(self, probe_samples, stim_samples):
        """
        Compute periodic distance along each dimension independently.

        Parameters
        ----------
        probe_samples : ndarray, shape (batch_size, n_dims)
        stim_samples  : ndarray, shape (batch_size, n_objects_per_trial, n_dims)

        Returns
        -------
        dist : ndarray, shape (batch_size, n_objects_per_trial, n_dims)
        """
        d = np.abs(probe_samples[:, np.newaxis, :] - stim_samples)
        return np.minimum(d, self._periods[np.newaxis, np.newaxis, :] - d)

    def compute_closest_stimulus(self, probe_samples, stim_samples):
        """
        Parameters
        ----------
        probe_samples : ndarray, shape (batch_size, n_dims)
        stim_samples  : ndarray, shape (batch_size, n_objects_per_trial, n_dims)

        Returns
        -------
        one_hot : ndarray, shape (batch_size, n_objects_per_trial)
        """
        per_dim = self._periodic_dist_per_dim(probe_samples, stim_samples)
        # per_dim: (batch_size, n_objects_per_trial, n_dims)
        if self.distance == 'squared':
            dist = np.sum(per_dim ** 2, axis=-1)   # (batch_size, n_objects_per_trial)
        else:  # 'min'
            dist = np.min(per_dim, axis=-1)         # (batch_size, n_objects_per_trial)

        closest = np.argmin(dist, axis=-1)          # (batch_size,)
        batch_size = probe_samples.shape[0]
        one_hot = np.zeros((batch_size, self.obj_per_trial))
        one_hot[np.arange(batch_size), closest] = 1.0
        return one_hot

    def sample_batch(self, batch_size=None):
        """
        Sample a batch from each sub-dataset and stack into N-dimensional trials.

        Returns
        -------
        probe_samples : ndarray, shape (batch_size, n_dims)
        stim_samples  : ndarray, shape (batch_size, n_objects_per_trial, n_dims)
        closest_stim_to_probe_one_hot : ndarray, shape (batch_size, n_objects_per_trial)
        """
        if batch_size is None:
            batch_size = self.batch_size

        probes, stims = [], []
        for ds in self.datasets:
            p, s, _ = ds.sample_batch(batch_size=batch_size)
            probes.append(p)   # (batch_size,)
            stims.append(s)    # (batch_size, n_objects_per_trial)

        probe_samples = np.stack(probes, axis=-1)   # (batch_size, n_dims)
        stim_samples  = np.stack(stims,  axis=-1)   # (batch_size, n_objects_per_trial, n_dims)
        one_hot = self.compute_closest_stimulus(probe_samples, stim_samples)
        return probe_samples, stim_samples, one_hot


class UniformNDDataset(TorusDataset):
    """
    Uniform sampling in N latent dimensions without periodicity.

    Sampling is identical to TorusDataset (uniform in [0, torus_period)^n),
    but the closest-stimulus label uses plain Euclidean distance instead of
    the toroidal (wrap-around) distance.
    """

    def generate_outlier_samples(self, n_samples):
        if n_samples == 0:
            return np.empty((0, self.relevant_features)), np.empty((0, self.n_latent_dim))
        chosen_centroids = self.outlier_centroids[
            np.random.choice(self.n_high_freq_objects, size=n_samples)
        ]
        noise1 = np.random.normal(0.0, self.high_freq_objects_spread,
                                  size=(n_samples, self.relevant_features))
        noise2 = np.random.normal(0.0, self.high_freq_objects_spread,
                                  size=(n_samples, self.relevant_features))
        outlier_samples = np.clip(chosen_centroids + noise1, 0.0, self.torus_period)
        chosen_centroids = np.clip(chosen_centroids + noise2, 0.0, self.torus_period)
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(outlier_samples)
            outlier_samples = np.hstack((outlier_samples, extra_feats))
            centroids_extra_feats = self.map_to_extra_features(chosen_centroids)
            chosen_centroids = np.hstack((chosen_centroids, centroids_extra_feats))
        return chosen_centroids, outlier_samples

    def compute_closest_stimulus(self, latent_features_probe, latent_features_stim):
        diff = latent_features_probe[:, np.newaxis, :] - latent_features_stim
        prob_to_stim_dist = np.linalg.norm(diff, axis=-1)
        batch_size = latent_features_probe.shape[0]
        closest_stim_to_probe = np.argmin(prob_to_stim_dist, axis=-1)
        closest_stim_to_probe_one_hot = np.zeros((batch_size, self.obj_per_trial))
        closest_stim_to_probe_one_hot[np.arange(batch_size), closest_stim_to_probe] = 1
        return closest_stim_to_probe_one_hot


class RangeFeatureDataset(LatentFeatureDataset):

    def __init__(self, options):
        super().__init__(options)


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
    dim_size: int,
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
    # print(shape)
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

    # print(noise.ndim, P.shape)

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


@jit
def relu_decoder(z, W, b):
    return jnp.maximum(0, jnp.dot(W, z) + b)

@jit
def batch_relu_decoder(z_batch, W, b):
    return vmap(relu_decoder, in_axes=(0, None, None))(z_batch, W, b)

@jit
def tanh_decoder(z, W, b):
    return jnp.tanh(jnp.dot(W, z) + b)

@jit
def batch_tanh_decoder(z_batch, W, b):
    return vmap(tanh_decoder, in_axes=(0, None, None))(z_batch, W, b)

from .sounds_data import SoundsDataGenerator