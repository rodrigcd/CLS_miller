import numpy as np
from clsm.data_generation import TorusDataset


class SoundsDataGenerator(TorusDataset):
    """
    Dataset where the latent variable is a continuous note number n (semitones).

    Perceptual distance is the Shepard helix metric, which captures two aspects
    of pitch perception simultaneously:
      - Tone height  : linear in n — higher notes are always perceived as higher.
      - Tone chroma  : circular with period 12 — notes an octave apart share the
                       same chroma and are closer than notes a tritone apart.

    The combined distance is the Euclidean metric on the 3-D helix
        (chroma_weight·cos(2πn/12), chroma_weight·sin(2πn/12), height_weight·n):

        d(n1, n2) = sqrt(
            2 · chroma_weight² · (1 - cos(2π · Δn / 12))
            + (height_weight · Δn)²
        )

    where Δn = n1 - n2. Examples (default weights):
      |Δn| =  1  (semitone) : ≈ 0.53  (very close)
      |Δn| =  6  (tritone)  : ≈ 2.06  (max chroma + moderate height)
      |Δn| = 12  (octave)   : = 1.00  (zero chroma, only height — closer than tritone)
      |Δn| = 24  (2 octaves): = 2.00  (farther, but still chroma-aligned)

    The latent space spans [n_min, n_max] and is NOT periodic — notes do not
    wrap around. Seam oversampling (from TorusDataset) defaults to False.

    Parameters (from options, all have defaults via getattr)
    --------------------------------------------------------
    n_min         : float  Lowest note number to sample (default 0).
    n_max         : float  Highest note number to sample (default 36 = 3 octaves).
    chroma_weight : float  Radius of the circular chroma component (default 1.0).
    height_weight : float  Scaling of the linear height component per semitone
                           (default 1/12, so one octave contributes height distance 1).
    """

    def __init__(self, options):
        self.n_min         = getattr(options, 'n_min',         0.0)
        self.n_max         = getattr(options, 'n_max',         36.0)
        self.chroma_weight     = getattr(options, 'chroma_weight',     1.0)
        self.height_weight     = getattr(options, 'height_weight',     1 / 12)
        self.oversample_octave = getattr(options, 'oversample_octave', False)
        self.octave_fraction   = getattr(options, 'octave_fraction',   0.3)
        self.octave_width      = getattr(options, 'octave_width',      0.5)  # semitones
        # torus_period = 12: one octave in semitones, used as the chroma period
        super().__init__(options, torus_period=12.0)

    # ------------------------------------------------------------------
    # Override outlier centroids to use note range instead of [0, 12)
    # ------------------------------------------------------------------

    def set_outlier_centroids(self):
        self.outlier_centroids = np.random.uniform(
            low=self.n_min,
            high=self.n_max,
            size=(self.n_high_freq_objects, self.relevant_features),
        )

    # ------------------------------------------------------------------
    # Overridden sampling — note range [n_min, n_max], no wrapping
    # ------------------------------------------------------------------

    def generate_latent_samples(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        note_numbers = np.random.uniform(
            low=self.n_min,
            high=self.n_max,
            size=(batch_size, self.relevant_features),
        )
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(note_numbers)
            note_numbers = np.hstack((note_numbers, extra_feats))
        return note_numbers

    def generate_outlier_samples(self, n_samples):
        if n_samples == 0:
            return (np.empty((0, self.relevant_features)),
                    np.empty((0, self.n_latent_dim)))
        chosen_centroids = self.outlier_centroids[
            np.random.choice(self.n_high_freq_objects, size=n_samples)
        ]
        noise1 = np.random.normal(0.0, self.high_freq_objects_spread,
                                  size=(n_samples, self.relevant_features))
        noise2 = np.random.normal(0.0, self.high_freq_objects_spread,
                                  size=(n_samples, self.relevant_features))
        # Clip to valid note range (no wrapping — the helix is not periodic)
        outlier_samples     = np.clip(chosen_centroids + noise1, self.n_min, self.n_max)
        chosen_centroids_n2 = np.clip(chosen_centroids + noise2, self.n_min, self.n_max)
        if self.extra_features > 0:
            extra_feats = self.map_to_extra_features(outlier_samples)
            outlier_samples = np.hstack((outlier_samples, extra_feats))
            centroids_extra = self.map_to_extra_features(chosen_centroids_n2)
            chosen_centroids_n2 = np.hstack((chosen_centroids_n2, centroids_extra))
        return chosen_centroids_n2, outlier_samples

    def sample_uniform_latent(self, points_per_dim=100):
        axes = [
            np.linspace(self.n_min, self.n_max, points_per_dim)
            for _ in range(self.n_latent_dim)
        ]
        mesh = np.meshgrid(*axes)
        latent_points = np.stack(mesh, axis=-1).reshape(-1, self.n_latent_dim)
        observations = self.latent_to_observation(latent_points)
        return latent_points, observations

    # ------------------------------------------------------------------
    # Octave oversampling
    # ------------------------------------------------------------------

    def _generate_octave_samples(self, batch_size):
        """
        Generate trials where one planted stimulus is exactly one octave (12
        semitones ± octave_width) above or below the probe, so the agent sees
        many examples of the octave-similarity structure.

        Direction (up / down) is chosen randomly per trial, constrained to
        stay within [n_min, n_max].
        """
        probe_rel = np.random.uniform(self.n_min, self.n_max,
                                      size=(batch_size, self.relevant_features))

        can_go_up   = probe_rel + 12 <= self.n_max   # (B, rel)
        can_go_down = probe_rel - 12 >= self.n_min

        # Random direction when both are valid; forced otherwise
        rand_up = np.random.rand(batch_size, self.relevant_features) < 0.5
        go_up   = np.where(can_go_up & can_go_down, rand_up, can_go_up)

        octave_shift = np.where(go_up, 12.0, -12.0)
        noise        = np.random.uniform(-self.octave_width, self.octave_width,
                                         size=probe_rel.shape)
        planted_rel  = np.clip(probe_rel + octave_shift + noise,
                               self.n_min, self.n_max)

        rest_rel = np.random.uniform(self.n_min, self.n_max,
                                     size=(batch_size,
                                           self.obj_per_trial - 1,
                                           self.relevant_features))

        stim_rel = np.concatenate([planted_rel[:, np.newaxis, :], rest_rel], axis=1)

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

        from clsm.data_generation import LatentFeatureDataset
        normal_sampler = LatentFeatureDataset.sample_latent_batch

        if not self.oversample_octave:
            return normal_sampler(self, batch_size)

        n_octave = int(batch_size * self.octave_fraction)
        n_normal = batch_size - n_octave

        oct_probe, oct_stim = self._generate_octave_samples(n_octave)

        if n_normal > 0:
            norm_probe, norm_stim = normal_sampler(self, n_normal)
            probe = np.concatenate([norm_probe, oct_probe], axis=0)
            stim  = np.concatenate([norm_stim,  oct_stim],  axis=0)
        else:
            probe = oct_probe
            stim  = oct_stim

        idx = np.random.permutation(batch_size)
        return probe[idx], stim[idx]

    # ------------------------------------------------------------------
    # Shepard helix distance
    # ------------------------------------------------------------------

    def compute_closest_stimulus(self, latent_features_probe, latent_features_stim):
        """
        Select the closest stimulus using the Shepard helix metric.

        Chroma component: 2 · chroma_weight² · (1 - cos(2π · Δn / 12))
        Height component: (height_weight · Δn)²
        Total distance  : sqrt(sum over latent dims of both components)
        """
        diff   = latent_features_probe[:, np.newaxis, :] - latent_features_stim
        chroma = 2 * self.chroma_weight ** 2 * (1 - np.cos(2 * np.pi * diff / 12))
        height = (self.height_weight * diff) ** 2
        dist   = np.sqrt(np.sum(chroma + height, axis=-1))     # (B, n_obj)

        batch_size  = latent_features_probe.shape[0]
        closest_idx = np.argmin(dist, axis=-1)
        one_hot     = np.zeros((batch_size, self.obj_per_trial))
        one_hot[np.arange(batch_size), closest_idx] = 1
        return one_hot
