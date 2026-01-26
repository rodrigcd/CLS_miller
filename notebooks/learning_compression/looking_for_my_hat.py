import os.path

import matplotlib.pyplot as plt
import numpy as np
import pickle
import pandas as pd
from torch.fx.experimental.graph_gradual_typechecker import first_two_eq
from tqdm import tqdm
import jax.numpy as jnp
from jax import grad, jit, vmap, value_and_grad
import os, sys
import argparse

from clsm.utils import Options, load_plot_config, check_dir

def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--slurm-id', type=int, default=0
    )

    args = parser.parse_args(argv)
    args = vars(args)
    run_id = args["slurm_id"]

    figure_path = "hat_figures/"

    distance_strings = ["sin**2", "dist**2", "abs_dist"]
    number_of_elements = [5, 6, 7, 8, 9]
    noise_values = [0.01, 0.05, 0.1, 0.15, 0.2]

    all_combinations = []
    for distance_str in distance_strings:
        for num_elements in number_of_elements:
            for noise in noise_values:
                all_combinations.append({'distance_str': distance_str,
                                         'num_elements': num_elements,
                                         'noise': noise})

    run_combinations = all_combinations[run_id]
    distance_str = run_combinations['distance_str']
    num_elements = run_combinations['num_elements']
    noise = run_combinations['noise']

    print(f"Computing for distance: {distance_str}, num_elements: {num_elements}, noise: {noise}")
    compute_sim_pattern(distance_str=distance_str,
                        number_of_elements=num_elements,
                        amount_of_noise=noise,
                        figure_path=figure_path)


def compute_sim_pattern(distance_str="sin**2", figure_path="hat_figures/",
                        number_of_elements=7, amount_of_noise=0.1):
    load_plot_config()

    experiment_config_str = f"dist_{distance_str}_numelements_{number_of_elements}_noise_{amount_of_noise}"

    (distance, gen_prob, many_probes_gen_prob,
     get_closest_beta, multiple_stim_closest_betas,
     available_information,
     negative_log_likelihood, beta_gradient) = built_functions(distance=distance_str)

    options = Options()
    options.seed = 10
    options.n_points = number_of_elements
    options.generalization_probes = 5000
    options.beta = 14.0  # Generalization Decay Rate
    options.decision_noise = amount_of_noise
    options.distribution = np.random.uniform
    options.stimulus_range = (-1e-6, 1.0 + 1e-6)
    options.stimulus_color = "C0"
    options.label_fontsize = 16
    options.legend_fontsize = 12
    options.linewidth = 3.0
    options.tick_fontsize = 14

    initial_beta = jnp.array([2.0])
    learning_rate = 0.5
    n_iterations = 100000
    beta_s_range = jnp.array([0.5])

    beta = initial_beta
    all_betas = []
    all_nnl = []
    gradients = []
    for i in tqdm(range(n_iterations)):
        all_stimulus = options.distribution(low=options.stimulus_range[0], high=options.stimulus_range[1],
                                            size=options.n_points)
        gen_stim = options.distribution(low=options.stimulus_range[0], high=options.stimulus_range[1],
                                        size=options.generalization_probes)
        nnl, grad_beta = beta_gradient(beta, all_stimulus, gen_stim, options.decision_noise, beta_s_range)
        beta -= learning_rate * grad_beta
        all_betas.append(np.array(beta))
        all_nnl.append(np.array(nnl))
        gradients.append(np.array(grad_beta))

    n_betas = 100
    x_axis_colormap = plt.cm.hsv
    optimal_beta = all_betas[np.argmin(all_nnl)]
    minimum_beta = 2.0
    beta_colors = x_axis_colormap(np.linspace(0, 1, n_betas))
    initial_beta = jnp.ones(n_betas) * optimal_beta
    beta_s_range = jnp.linspace(0.0, 1.0, n_betas)
    learning_rate = 2.0
    n_iterations = 5000001
    options.decision_noise = amount_of_noise

    potential_stim_colors = np.linspace(0, 1.0, number_of_elements)
    probe_range = (0.0, 1.0)

    beta = initial_beta
    all_betas = []
    all_nnl = []
    gradients = []

    for i in tqdm(range(n_iterations)):
        random_sample = np.random.uniform()

        all_stimulus = options.distribution(low=probe_range[0], high=probe_range[1], size=len(
            potential_stim_colors))  # np.random.choice(potential_stim_colors, options.n_points)
        gen_stim = potential_stim_colors  # + np.random.normal(scale=0.01, size=len(potential_stim_colors))
        # options.distribution(low=probe_range[0], high=probe_range[1], size=options.generalization_probes)

        nnl, grad_beta = beta_gradient(beta, all_stimulus, gen_stim, options.decision_noise, beta_s_range)
        beta -= learning_rate * grad_beta
        # limit beta to be non-negative small number
        beta = jnp.maximum(beta, minimum_beta)
        all_betas.append(np.array(beta))
        all_nnl.append(np.array(nnl))
        gradients.append(np.array(grad_beta))

    all_betas = np.array(all_betas)
    gradients = np.array(gradients)
    print(all_betas.shape)

    f, ax = plt.subplots(1, 1, figsize=(6, 4))

    smooth_nnl = pd.Series(all_nnl).rolling(window=1000, min_periods=1).mean()
    ax.plot(smooth_nnl, lw=options.linewidth)
    ax.set_xlabel('Iteration', fontsize=options.label_fontsize)
    ax.set_ylabel('Negative Log Likelihood', fontsize=options.label_fontsize)
    ax.tick_params(labelsize=options.tick_fontsize)
    plt.tight_layout()
    check_dir(os.path.join(figure_path, 'nll_learning'))
    plt.savefig(os.path.join(figure_path, 'nll_learning', f'nll_learning_{experiment_config_str}.pdf'))
    plt.savefig(os.path.join(figure_path, 'nll_learning', f'nll_learning_{experiment_config_str}.png'))

    f, ax = plt.subplots(figsize=(12, 5))

    plot_every = 100000
    colors = plt.cm.viridis(np.linspace(0, 1, n_iterations // plot_every + 1))
    for i in range(n_iterations):
        if i % plot_every == 0:
            # ax.plot(beta_s_range, all_betas[i], alpha=0.3, lw=options.linewidth, color=colors[i // plot_every])
            smooth_beta = pd.DataFrame(np.array(all_betas[i, :])).rolling(window=1, min_periods=1).mean()
            ax.plot(beta_s_range, smooth_beta, marker='o', lw=options.linewidth,
                    color=colors[i // plot_every])  # , label=f'Iter {i}')
            ax.set_xlabel('Stimulus', fontsize=options.label_fontsize)
            ax.set_ylabel(r'Learned $\beta$', fontsize=options.label_fontsize)

    # probe range vertical lines
    for probe in potential_stim_colors:
        ax.axvline(probe, color='r', linestyle='--', lw=options.linewidth)

    # Adding colormap indicating iteration progression
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0, vmax=n_iterations))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Iteration', fontsize=options.label_fontsize)
    cbar.ax.tick_params(labelsize=options.tick_fontsize)

    # put colormarp as in the x axis as the labels
    sm = plt.cm.ScalarMappable(cmap=x_axis_colormap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.0)
    cbar.set_label('Stimulus Value', fontsize=options.label_fontsize)
    ax.set_xlim([0, 1])
    # colorbar tick fontsize
    cbar.ax.tick_params(labelsize=options.tick_fontsize)
    # Y axis tick fontsize
    ax.yaxis.set_tick_params(labelsize=options.tick_fontsize)

    # Remove x ticks, labels and axis line
    ax.xaxis.set_ticks_position('none')
    ax.set_xticklabels([])
    plt.tight_layout()
    check_dir(os.path.join(figure_path, 'learned_beta'))
    plt.savefig(os.path.join(figure_path, 'learned_beta', f'learned_beta_{experiment_config_str}.pdf'))
    plt.savefig(os.path.join(figure_path, 'learned_beta', f'learned_beta_{experiment_config_str}.png'))


    ## Measure similarity from probe to all stimuli
    opt_beta = all_betas[n_iterations - 1, :]
    print(opt_beta.shape)

    sim_by_distance = []
    centered_stim_index = number_of_elements // 2
    for i, s in enumerate(np.linspace(0, 1.0, len(opt_beta))):
        sim_by_distance.append(np.exp(-opt_beta[i] * distance(s, potential_stim_colors[centered_stim_index])))

    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(np.linspace(0, 1.0, len(opt_beta)), sim_by_distance)
    # ax.set_yscale("log")
    ax[0].axhline(0, color='r', linestyle='--', lw=options.linewidth)
    ax[0].set_xlabel("color")
    ax[0].set_ylabel("similarity")

    ax[1].plot(np.linspace(0, 1.0, len(opt_beta)), sim_by_distance)
    ax[1].set_yscale("log")
    ax[1].axhline(0, color='r', linestyle='--', lw=options.linewidth)
    ax[1].set_xlabel("color")
    ax[1].set_ylabel("similarity")

    plt.tight_layout()
    check_dir(os.path.join(figure_path, 'similarity_pattern'))
    plt.savefig(os.path.join(figure_path, 'similarity_pattern', f'similarity_pattern_{experiment_config_str}.pdf'))
    plt.savefig(os.path.join(figure_path, 'similarity_pattern', f'similarity_pattern_{experiment_config_str}.png'))


def built_functions(distance="sin**2"):

    if distance == "sin**2":
        @jit
        def distance(si, sj):
            stacked_dist = jnp.stack([jnp.abs(si - sj),
                                      jnp.abs(si - sj - 1),
                                      jnp.abs(si - sj + 1)], axis=0)
            dist = jnp.min(stacked_dist, axis=0)
            return jnp.sin(dist * jnp.pi) ** 2  # Dist
    elif distance == "dist**2":
        def distance(si, sj):
            stacked_dist = jnp.stack([jnp.abs(si - sj),
                                      jnp.abs(si - sj - 1),
                                      jnp.abs(si - sj + 1)], axis=0)
            dist = jnp.min(stacked_dist, axis=0)
            return dist**2
    elif distance == "abs_dist":
        def distance(si, sj):
            stacked_dist = jnp.stack([jnp.abs(si - sj),
                                      jnp.abs(si - sj - 1),
                                      jnp.abs(si - sj + 1)], axis=0)
            dist = jnp.min(stacked_dist, axis=0)
            return dist
    else:
        raise ValueError("Distance not recognized")

    @jit
    def distances_and_betas(probe_s, all_sj, beta, beta_s_range):
        # beta is an array of shape (n_betas,) with one constant per stimulus value
        # beta_s_range is an array of shape (n_betas,) with the stimulus values corresponding to each beta
        all_distances = vmap(lambda sj: distance(probe_s, sj))(all_sj)  # shape (n_stimuli,)
        beta_per_sj = vmap(lambda sj: beta[jnp.argmin(jnp.abs(beta_s_range - sj))])(all_sj)  # shape (n_stimuli,)
        return all_distances, beta_per_sj

    @jit
    def gen_prob(probe_s, all_sj, beta, beta_s_range, noise):
        all_distances, beta_per_sj = distances_and_betas(probe_s, all_sj, beta, beta_s_range)
        min_dist = jnp.min(all_distances)
        argmin_dist = jnp.argmin(all_distances)
        numerator = jnp.exp(-min_dist * beta_per_sj[argmin_dist]) + noise
        denominator = noise * len(all_distances) + jnp.sum(jnp.exp(-all_distances * beta_per_sj))
        return numerator / denominator

    @jit
    def many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise):
        return vmap(lambda probe_s: gen_prob(probe_s, all_sj, beta, beta_s_range, noise))(probe_s_array)

    def get_closest_beta(stimulus, betas, beta_s_range):
        idx = (jnp.abs(beta_s_range - stimulus)).argmin()
        return betas[idx], idx

    def multiple_stim_closest_betas(stimuli, betas, beta_s_range):
        return vmap(lambda s: get_closest_beta(s, betas, beta_s_range))(stimuli)

    @jit
    def available_information(prob, n_samples):
        return prob * jnp.log2(n_samples * prob) + (1 - prob) * jnp.log2(n_samples / (n_samples - 1) * (1 - prob))

    ### Now we learn beta
    @jit
    def negative_log_likelihood(beta, all_sj, probe_s_array, noise, beta_s_range):
        pred_probs = jnp.mean(many_probes_gen_prob(probe_s_array, all_sj, beta, beta_s_range, noise))
        nll = -jnp.log(pred_probs + 1e-10)  # Adding a small constant to avoid log(0)
        return nll

    @jit
    def beta_gradient(beta, all_sj, probe_s_array, noise, beta_s_range):
        return value_and_grad(negative_log_likelihood, argnums=0)(beta, all_sj, probe_s_array, noise, beta_s_range)

    return (distance, gen_prob, many_probes_gen_prob,
            get_closest_beta, multiple_stim_closest_betas,
            available_information,
            negative_log_likelihood, beta_gradient)


if __name__ == "__main__":
    main(sys.argv[1:])
