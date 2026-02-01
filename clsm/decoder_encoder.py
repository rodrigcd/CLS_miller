import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

# @jit
# def relu_encoder(x, W, b):
#     return jnp.maximum(0, jnp.dot(W, x) + b)
#
# @jit
# def batch_relu_encoder(x_batch, W, b):
#     return vmap(relu_encoder, in_axes=(0, None, None))(x_batch, W, b)
#
# @jit
# def tanh_encoder(x, W, b):
#     return jnp.tanh(jnp.dot(W, x) + b)
#
# @jit
# def sofplus_encoder(x, W, b):
#     return jnp.log1p(jnp.exp(jnp.dot(W, x) + b) + 1)
#
# @jit
# def batch_softplus_encoder(x_batch, W, b):
#     return vmap(sofplus_encoder, in_axes=(0, None, None))(x_batch, W, b)
#
# @jit
# def linear_decoder(z, W, b):
#     return jnp.dot(W, z) + b
#
# @jit
# def batch_linear_decoder(z, W, b):
#     return vmap(linear_decoder, in_axes=(0, None, None))(z, W, b)
#
# @jit
# def relu_decoder(z, W, b):
#     return jnp.maximum(0, jnp.dot(W, z) + b)
#
# @jit
# def batch_relu_decoder(z_batch, W, b):
#     return vmap(relu_decoder, in_axes=(0, None, None))(z_batch, W, b)
#
# @jit
# def L2_regularization(act_or_weights):
#     return jnp.sum(act_or_weights ** 2)


