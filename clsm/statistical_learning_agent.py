"""Competition-adjusted KDE classifier — JAX/JIT version.

Implements the multi-query competitive-assignment model:

    kernel            k(x, y) = exp(-beta ||x - y||) + delta
    responsibility    r_im    = k(x_i,x_m)^r_temp / sum_m' k(x_i,x_m')^r_temp
    class evidence    A_mc    = sum_i r_im 1[y_i=c] k(x_i,x_m)
    total evidence    E_m     = sum_i r_im k(x_i,x_m)
    posterior         p(c|x_m) = A_mc / E_m

delta can instead be placed at the posterior level (delta_in_probs=True):
kernel delta is forced to 0 and the posterior becomes

    posterior         p(c|x_m) = (A_mc + delta) / (E_m + C*delta)

where C is the number of classes.

Shapes: n training points, M queries, C classes, D feature dimensions.
    X_train (n, D)   y_train (n,)   X_query (M, D)
    K (n, M)   R (n, M)   A (M, C)   E (M,)   P (M, C)
"""

import jax.numpy as jnp
from jax import jit, vmap


@jit
def kernel(x, y, beta, delta):
    """k(x, y) = exp(-beta ||x - y||) + delta.  x, y: (D,) -> scalar."""
    return jnp.exp(-beta * jnp.linalg.norm(x - y)) + delta


@jit
def kernel_row(xi, X_query, beta, delta):
    """Kernel values for one training point xi against all M queries. Returns (M,)."""
    return vmap(kernel, in_axes=(None, 0, None, None))(xi, X_query, beta, delta)


@jit
def kernel_matrix(X_train, X_query, beta, delta):
    """K[i,m] = k(X_train[i], X_query[m]).  Returns (n, M)."""
    return vmap(kernel_row, in_axes=(0, None, None, None))(X_train, X_query, beta, delta)


@jit
def responsibility(K, r_temp):
    """r_im = K[i,m]^r_temp / sum_{m'} K[i,m']^r_temp.  Rows sum to 1.

    r_temp=1: proportional; r_temp->inf: winner-take-all; r_temp=0: uniform (1/M).
    Row-max rescaling before exponentiation avoids overflow, result is exact.
    """
    K_scaled = K / K.max(axis=1, keepdims=True)
    W = K_scaled ** r_temp
    return W / W.sum(axis=1, keepdims=True)


@jit
def class_evidence(K, R, y_onehot):
    """A_mc = sum_i r_im 1[y_i=c] k(x_i,x_m).

    K       : (n, M)
    R       : (n, M)
    y_onehot: (n, C)
    Returns (M, C).
    """
    weighted = R * K                  # (n, M)
    return weighted.T @ y_onehot      # (M, n) @ (n, C) -> (M, C)


@jit
def total_evidence(K, R):
    """E_m = sum_i r_im k(x_i,x_m).  Returns (M,)."""
    return (R * K).sum(axis=0)


@jit
def competitive_posterior(X_train, y_onehot, X_query, beta, delta, r_temp, delta_in_probs=False):
    """Competition-adjusted posterior p(y=c|x_m).

    Parameters
    ----------
    X_train  : (n, D)
    y_onehot : (n, C)  one-hot class labels
    X_query  : (M, D)
    beta, delta, r_temp : scalars
    delta_in_probs : bool
        If False (default), delta acts inside the kernel as usual and
        p(c|x_m) = A_mc / E_m.
        If True, the kernel delta is forced to 0 and delta instead shifts
        the posterior: p(c|x_m) = (A_mc + delta) / (E_m + C*delta).

    Returns
    -------
    P : (M, C)  posterior probabilities (rows sum to 1)
    A : (M, C)  class evidence
    E : (M,)    total evidence per query
    """
    is_prob_delta = jnp.asarray(delta_in_probs, dtype=float)
    kernel_delta = delta * (1.0 - is_prob_delta)
    probs_delta = delta * is_prob_delta

    K = kernel_matrix(X_train, X_query, beta, kernel_delta)  # (n, M)
    R = responsibility(K, r_temp)                             # (n, M)
    A = class_evidence(K, R, y_onehot)                       # (M, C)
    E = total_evidence(K, R)                                  # (M,)
    C = y_onehot.shape[1]
    P = (A + probs_delta) / (E[:, None] + C * probs_delta)   # (M, C)
    return P, A, E


class CompetitivePosteriorAgent:
    """
    Competition-adjusted KDE classifier for multidimensional inputs.

    kernel            k(x, y) = exp(-beta ||x - y||) + delta
    responsibility    r_im    = k(x_i,x_m)^r_temp / sum_m' k(x_i,x_m')^r_temp
    class evidence    A_mc    = sum_i r_im 1[y_i=c] k(x_i,x_m)
    total evidence    E_m     = sum_i r_im k(x_i,x_m)
    posterior         p(c|x_m) = A_mc / E_m

    If delta_in_probs is True, kernel delta is forced to 0 and delta instead
    shifts the posterior: p(c|x_m) = (A_mc + delta) / (E_m + C*delta).

    Required options fields
    -----------------------
    beta        : float  kernel decay rate
    delta       : float  additive noise floor (kernel or posterior, see delta_in_probs)
    r_temp      : float  responsibility temperature
    num_classes : int    number of classes C

    Optional options fields
    -----------------------
    delta_in_probs : bool  place delta at the posterior level instead of the kernel (default False)
    """

    def __init__(self, options):
        self.default_options = options
        self.beta            = float(options.beta)
        self.delta           = float(options.delta)
        self.r_temp          = float(options.r_temp)
        self.num_classes     = int(options.num_classes)
        self.delta_in_probs  = bool(getattr(options, 'delta_in_probs', False))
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

    def _to_2d(self, X):
        X = jnp.asarray(X, dtype=float)
        return X[:, None] if X.ndim == 1 else X

    def _to_onehot(self, y_train):
        return jnp.eye(self.num_classes)[jnp.asarray(y_train, dtype=int)]

    def batch_posterior(self, X_train, y_train, X_query):
        """
        Parameters
        ----------
        X_train : (n, D) or (n,) for 1-D input
        y_train : (n,)  integer class labels in [0, num_classes)
        X_query : (M, D) or (M,) for 1-D input

        Returns
        -------
        P : (M, C)  posterior probabilities
        A : (M, C)  class evidence
        E : (M,)    total evidence
        """
        X_tr = self._to_2d(X_train)
        X_q  = self._to_2d(X_query)
        y_oh = self._to_onehot(y_train)
        return competitive_posterior(X_tr, y_oh, X_q, self.beta, self.delta, self.r_temp,
                                      self.delta_in_probs)

    def negative_log_likelihood(self, X_train, y_train, X_query, y_query):
        """
        NLL of predicting y_query classes for X_query given training data.

        y_query : (M,) integer class labels for each query point
        """
        P, _, _ = self.batch_posterior(X_train, y_train, X_query)
        y_q = jnp.asarray(y_query, dtype=int)
        probs = P[jnp.arange(len(y_q)), y_q]
        return float(-jnp.mean(jnp.log(probs + 1e-10)))


if __name__ == "__main__":
    import numpy as np
    from types import SimpleNamespace

    # Toy 1-D data: class 0 on the left, class 1 on the right.
    X_train = np.array([-2.0, -1.5, -1.0, 1.0, 1.5, 2.0])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    opts = SimpleNamespace(beta=1.0, delta=0.05, r_temp=1.0, num_classes=2)
    agent = CompetitivePosteriorAgent(opts)

    # Single query — no competition — reduces to plain KDE posterior.
    x0 = -1.5
    P0, _, E0 = agent.batch_posterior(X_train, y_train, [x0])
    print("\nSingle query (no competition):")
    print(f"  x0={x0}:  E={E0[0]:.4f}  p(0)={P0[0, 0]:.4f}  p(1)={P0[0, 1]:.4f}\n")

    # Slide a competitor toward q0 and watch its evidence fall.
    print("Competitor q1 approaching q0 = -1.5:")
    print(f"  {'q1':>6} {'E(q0)':>9} {'p(0|q0)':>9} {'p(1|q0)':>9}")
    for x1 in (3.0, 1.0, -0.5, -1.0, -1.5):
        P, _, E = agent.batch_posterior(X_train, y_train, [x0, x1])
        print(f"  {x1:6.1f} {E[0]:9.4f} {P[0, 0]:9.4f} {P[0, 1]:9.4f}")

    # 2-D example.
    print("\n2-D example:")
    X_train_2d = np.array([[-2., -1.], [-1., -2.], [1., 2.], [2., 1.]])
    y_train_2d = np.array([0, 0, 1, 1])
    X_query_2d = np.array([[0., 0.], [-1.5, -1.5]])
    P2, _, E2 = agent.batch_posterior(X_train_2d, y_train_2d, X_query_2d)
    for i, xq in enumerate(X_query_2d):
        print(f"  query {xq}: E={E2[i]:.4f}  p(0)={P2[i, 0]:.4f}  p(1)={P2[i, 1]:.4f}")