import numpy as np


class StatisticalLearningDataset:
    """
    Labeled dataset for evaluating the competitive posterior agent.

    Generation procedure
    --------------------
    1. Sample N points uniformly in [u1, u2]^D.
    2. Draw C distinct seed points from those N samples (one per class).
    3. Assign every remaining point to the class of its nearest seed
       (Euclidean distance), producing a Voronoi partition of the data.

    The resulting training set (X_train, y_train) is stored as attributes.

    Parameters
    ----------
    N    : int    number of data points
    D    : int    feature dimension
    C    : int    number of classes
    u1   : float  lower bound of the uniform distribution (per dimension)
    u2   : float  upper bound of the uniform distribution (per dimension)
    seed : int    random seed for reproducibility
    """

    def __init__(self, N, D, C, u1=0.0, u2=1.0, seed=0):
        self.N    = N
        self.D    = D
        self.C    = C
        self.u1   = u1
        self.u2   = u2
        self.seed = seed
        self._generate()

    def _generate(self):
        rng = np.random.default_rng(self.seed)

        X = rng.uniform(self.u1, self.u2, size=(self.N, self.D))

        seed_idx = rng.choice(self.N, size=self.C, replace=False)
        seeds    = X[seed_idx]                              # (C, D)

        dists = np.linalg.norm(
            X[:, None, :] - seeds[None, :, :], axis=-1     # (N, C)
        )
        y = np.argmin(dists, axis=1)                        # (N,)

        self.X_train      = X
        self.y_train      = y
        self.seed_indices = seed_idx
        self.seed_points  = seeds

    def sample_identification_batch(self, m, rng=None):
        """Return m randomly drawn samples from the training set.

        Parameters
        ----------
        m   : int                number of samples to draw (with replacement)
        rng : np.random.Generator | None   caller-supplied RNG; uses a fresh
              default_rng() if None

        Returns
        -------
        X : (m, D)  sampled points
        y : (m,)    their class labels
        """
        if rng is None:
            rng = np.random.default_rng()
        idx = rng.choice(self.N, size=m, replace=True)
        return self.X_train[idx], self.y_train[idx]

    def sample_generalization_batch(self, m, rng=None):
        """Draw m new points from U[u1, u2]^D and label them by nearest
        neighbour in the training set.

        Parameters
        ----------
        m   : int                number of new points to draw
        rng : np.random.Generator | None   caller-supplied RNG; uses a fresh
              default_rng() if None

        Returns
        -------
        X : (m, D)  newly sampled points
        y : (m,)    labels inherited from the nearest training point
        """
        if rng is None:
            rng = np.random.default_rng()
        X = rng.uniform(self.u1, self.u2, size=(m, self.D))
        dists = np.linalg.norm(
            X[:, None, :] - self.X_train[None, :, :], axis=-1  # (m, N)
        )
        nn_idx = np.argmin(dists, axis=1)                       # (m,)
        return X, self.y_train[nn_idx]

    def __repr__(self):
        counts = np.bincount(self.y_train, minlength=self.C)
        return (
            f"StatisticalLearningDataset("
            f"N={self.N}, D={self.D}, C={self.C}, "
            f"u1={self.u1}, u2={self.u2}, seed={self.seed}, "
            f"class_counts={counts.tolist()})"
        )


if __name__ == "__main__":
    ds = StatisticalLearningDataset(N=200, D=2, C=4, seed=42)
    print(ds)
    print(f"X_train: {ds.X_train.shape}  y_train: {ds.y_train.shape}")
    print(f"Seeds (indices): {ds.seed_indices}")
