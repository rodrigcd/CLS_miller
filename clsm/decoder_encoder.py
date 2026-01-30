import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

@jit
def relu_encoder(x, W, b):
    return jnp.maximum(0, jnp.dot(W, x) + b)

@jit
def tanh_encoder(x, W, b):
    return jnp.tanh(jnp.dot(W, x) + b)

@jit
def sofplus_encoder(x, W, b):
    return jnp.log1p(jnp.exp(jnp.dot(W, x) + b) + 1)

@jit
def linear_decoder(z, W, b):
    return jnp.dot(W, z) + b

@jit
def relu_decoder(z, W, b):
    return jnp.maximum(0, jnp.dot(W, z) + b)

@jit
def L2_regularization(act_or_weights):
    return jnp.sum(act_or_weights ** 2)


