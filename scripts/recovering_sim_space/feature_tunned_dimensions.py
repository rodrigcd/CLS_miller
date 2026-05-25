import os
import matplotlib.pyplot as plt
from itertools import product
from tqdm import tqdm
import copy
import sys

sys.path.append('../..')

import clsm.millers_law as millers_law
from clsm.data_generation import UniformNDDataset
from clsm.utils import load_plot_config, check_dir
from clsm.default_options import *
import argparse
import pickle as pkl


load_plot_config()


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--slurm-id', type=int, default=0)
    parser.add_argument('--save-run-path', type=str, default="all_results/")
    args = parser.parse_args(argv)
    args = vars(args)
    main_save_path = args['save_run_path']
    slurm_id = args["slurm_id"]

    uniform_nd_sweep_params = {
        "seed":          [0, 1, 2],
        "n_updates":     [100000],
        "learning_rate": [1e-4],
        "weight_reg":    [0.0, 1e-6, 1e-3],
        "activity_reg":  [1e-6, 5e-4, 1e-3],
        "n_latent_dim":  [2],
        "save_all_data": [False],
    }

    simulation_sweep = {"recovering_uniform_nd": uniform_nd_sweep_params}

    configuration_list = get_dict_config_per_id(simulation_sweep)

    check_dir(main_save_path)
    if not os.path.exists(main_save_path + 'sweep_config.txt'):
        with open(main_save_path + 'sweep_config.txt', 'w') as f:
            f.write(f"Total configurations: {len(configuration_list)}\n\n")
            for experiment, params in simulation_sweep.items():
                f.write(f"{experiment}:\n")
                for k, v in params.items():
                    f.write(f"    {k}: {v}\n")
                f.write(f"\n    --- all combinations ({sum(1 for c in configuration_list if c['experiment'] == experiment)}) ---\n")
                for i, config in enumerate(c for c in configuration_list if c['experiment'] == experiment):
                    f.write(f"    id {i}: {config}\n")
                f.write("\n")

    run_config = configuration_list[slurm_id]
    run_config["slurm_id"] = slurm_id

    print(run_config, len(configuration_list))

    if run_config["experiment"] == "recovering_uniform_nd":
        run_save_path = main_save_path + run_config["experiment"] + "/"
        recovering_uniform_nd(save_run_path=run_save_path, **run_config)
    else:
        print("Unknown experiment")


def get_dict_config_per_id(simulation_sweep):
    configuration_list = []
    for experiment_name, sweep_params in simulation_sweep.items():
        keys = list(sweep_params.keys())
        values = [sweep_params[k] for k in keys]
        for combo in product(*values):
            config = dict(zip(keys, combo))
            config["experiment"] = experiment_name
            configuration_list.append(config)
    return configuration_list


def recovering_uniform_nd(save_run_path, seed=2, save_every_n_steps=20, n_updates=500000,
                          learning_rate=1e-4, weight_reg=0.0, activity_reg=0.01,
                          initial_beta=15.0, n_latent_dim=2, obs_dim=20, sim_space_dim=2,
                          save_all_data=False, **kwargs):

    SAVE_RUN_PATH = save_run_path
    check_dir(SAVE_RUN_PATH)
    SLURM_ID = kwargs["slurm_id"]
    PREFIX = f"id{SLURM_ID}_"

    SAVE_EVERY_N_STEPS = save_every_n_steps
    N_UPDATES = n_updates
    LEARNING_RATE = learning_rate
    WEIGHT_REG = weight_reg
    ACTIVITY_REG = activity_reg
    INITIAL_BETA = initial_beta
    SEED = seed
    SAVE_ALL_DATA = save_all_data

    np.random.seed(SEED)
    default_agent_options.seed = SEED
    default_data_options.seed = SEED

    uniform_options = copy.deepcopy(default_data_options)
    uniform_options.relevant_features = n_latent_dim
    uniform_options.n_latent_dim = n_latent_dim
    uniform_options.extra_features = 0
    uniform_options.pairs_of_feature_cov = np.zeros(n_latent_dim * (n_latent_dim - 1) // 2)
    uniform_options.use_hypersphere = False
    uniform_options.obs_dim = obs_dim
    uniform_options.decoder_weights = np.random.normal(size=(uniform_options.obs_dim, uniform_options.n_latent_dim))
    uniform_options.decoder_bias = np.random.normal(loc=0.5, size=(uniform_options.obs_dim,))

    dataset = UniformNDDataset(uniform_options)
    dataset.print_attribute_shapes()

    agent_options = copy.deepcopy(default_agent_options)
    agent_options.similarity_space_dim = sim_space_dim
    agent_options.encoder_weights = np.random.normal(
        size=(agent_options.similarity_space_dim, uniform_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim,)) * default_agent_options.weight_scale

    agent = millers_law.SimSpaceAgent(agent_options)

    beta_range = np.linspace(1, 101, 200)
    noise_levels = [0.01, 0.05, 0.1]
    all_id_probs = []
    all_gen_probs = []
    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()

    for noise_level in tqdm(noise_levels):
        noise_id_prob = []
        noise_gen_prob = []
        for beta in beta_range:
            agent.replace_attribute('initial_beta', beta)
            agent.decision_noise = noise_level
            id_probe = obs_stim[:, 0, :]
            id_closest_to_probe = np.zeros_like(closest_to_probe)
            id_closest_to_probe[:, 0] = 1
            id_prob = agent.batch_gen_prob(id_probe, obs_stim, id_closest_to_probe)
            gen_prob = agent.batch_gen_prob(obs_probe, obs_stim, closest_to_probe)
            noise_id_prob.append(np.mean(id_prob))
            noise_gen_prob.append(np.mean(gen_prob))
        all_id_probs.append(noise_id_prob)
        all_gen_probs.append(noise_gen_prob)

    before_learning_id_probs = np.copy(all_id_probs)
    before_learning_gen_probs = np.copy(all_gen_probs)

    agent_options = copy.deepcopy(default_agent_options)
    agent_options.similarity_space_dim = sim_space_dim
    agent_options.encoder_weights = np.random.normal(
        size=(agent_options.similarity_space_dim, uniform_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim,)) * default_agent_options.weight_scale
    agent_options.initial_beta = INITIAL_BETA
    agent_options.W_b_learning_rate = LEARNING_RATE
    agent_options.weight_reg = WEIGHT_REG
    agent_options.activity_reg = ACTIVITY_REG
    agent_options.use_adam_update = True

    agent = millers_law.SimSpaceAgent(agent_options)
    agent_before = copy.deepcopy(agent)

    total_losses = []
    all_nll = []
    W_grads_norm = []
    b_grad_norm = []
    all_Ws = []
    all_bs = []
    all_W_norms = []
    probe_s_norm = []
    all_sj_norm = []

    for i in tqdm(range(N_UPDATES)):
        obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()
        total_loss, nll, W_grad, b_grad, probe_s, all_sj = agent.update(obs_probe, obs_stim, closest_to_probe)
        all_nll.append(np.array(nll))
        W_grads_norm.append(np.linalg.norm(W_grad))
        b_grad_norm.append(np.linalg.norm(b_grad))
        all_Ws.append(np.array(agent.W))
        all_bs.append(np.array(agent.b))
        all_W_norms.append(np.linalg.norm(all_Ws[-1].flatten()))
        probe_s_norm.append(np.linalg.norm(probe_s.flatten()))
        all_sj_norm.append(np.linalg.norm(all_sj.flatten()))
        total_losses.append(np.array(total_loss))

    plot_training(all_nll, W_grads_norm, b_grad_norm, all_W_norms, total_losses, probe_s_norm, all_sj_norm,
                  fig_save_path=SAVE_RUN_PATH + PREFIX + "training_dynamics.png")

    uni_latent, uni_obs = dataset.sample_uniform_latent(points_per_dim=40)
    uni_proj_before = np.array(agent_before.encode(uni_obs))
    uni_proj_after = np.array(agent.encode(uni_obs))

    T = dataset.torus_period
    n_dims_to_plot = min(n_latent_dim, 2)
    fig, axes = plt.subplots(n_dims_to_plot, 3, figsize=(15, 4.5 * n_dims_to_plot))
    if n_dims_to_plot == 1:
        axes = axes[np.newaxis, :]

    columns = [
        (uni_latent[:, 0], uni_latent[:, 1] if n_latent_dim > 1 else np.zeros(len(uni_latent)),
         'Latent space', 'dim 1', 'dim 2', True),
        (uni_proj_before[:, 0], uni_proj_before[:, 1], 'Sim. space — before', 'dim 1', 'dim 2', False),
        (uni_proj_after[:, 0],  uni_proj_after[:, 1],  'Sim. space — after',  'dim 1', 'dim 2', False),
    ]

    for row, dim_idx in enumerate(range(n_dims_to_plot)):
        c = uni_latent[:, dim_idx] / T
        dim_label = f'x{dim_idx + 1}'
        for col, (xdata, ydata, title, xlabel, ylabel, is_latent) in enumerate(columns):
            ax = axes[row, col]
            sc = ax.scatter(xdata, ydata, c=c, cmap='viridis', vmin=0, vmax=1,
                            s=10, linewidths=0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f'{title} — {dim_label}')
            plt.colorbar(sc, ax=ax, label=dim_label, shrink=0.8)
            if is_latent:
                ax.set_xlim(0, T)
                if n_latent_dim > 1:
                    ax.set_ylim(0, T)

    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "representations.png")
    plt.close()

    all_id_probs = []
    all_gen_probs = []
    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()

    for noise_level in tqdm(noise_levels):
        noise_id_prob = []
        noise_gen_prob = []
        for beta in beta_range:
            agent.replace_attribute('initial_beta', beta)
            agent.decision_noise = noise_level
            id_probe = obs_stim[:, 0, :]
            id_closest_to_probe = np.zeros_like(closest_to_probe)
            id_closest_to_probe[:, 0] = 1
            id_prob = agent.batch_gen_prob(id_probe, obs_stim, id_closest_to_probe)
            gen_prob = agent.batch_gen_prob(obs_probe, obs_stim, closest_to_probe)
            noise_id_prob.append(np.mean(id_prob))
            noise_gen_prob.append(np.mean(gen_prob))
        all_id_probs.append(noise_id_prob)
        all_gen_probs.append(noise_gen_prob)

    after_learning_id_probs = np.copy(all_id_probs)
    after_learning_gen_probs = np.copy(all_gen_probs)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey='col')
    rows = [
        (before_learning_id_probs, before_learning_gen_probs, 'Before learning'),
        (after_learning_id_probs,  after_learning_gen_probs,  'After learning'),
    ]
    for row_idx, (id_probs, gen_probs, label) in enumerate(rows):
        for i, noise_level in enumerate(noise_levels):
            axes[row_idx, 0].plot(beta_range, id_probs[i], label=r'$\Delta$=' + str(noise_level))
            axes[row_idx, 1].plot(beta_range, gen_probs[i], label=r'$\Delta$=' + str(noise_level))
        axes[row_idx, 0].set_title(f'{label} — Identification (uniform ND)')
        axes[row_idx, 1].set_title(f'{label} — Generalization (uniform ND)')
        axes[row_idx, 0].set_ylabel('Average Identification Prob')
        axes[row_idx, 1].set_ylabel('Average Generalization Prob')
        axes[row_idx, 0].legend(frameon=False)
        axes[row_idx, 1].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel(r'Generalization decay rate $\beta$')
    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "capacity_curves.png")
    plt.close()

    capacity_curves = {
        "before_learning_id_probs":  before_learning_id_probs,
        "after_learning_id_probs":   after_learning_id_probs,
        "before_learning_gen_probs": before_learning_gen_probs,
        "after_learning_gen_probs":  after_learning_gen_probs,
        "beta_range":                beta_range,
    }
    training_results = [total_losses, all_nll, W_grads_norm, b_grad_norm,
                        all_Ws, all_bs, all_W_norms, probe_s_norm, all_sj_norm]

    if SAVE_ALL_DATA:
        all_results = {"agent_options": agent_options, "uniform_options": uniform_options,
                       "training_results": training_results, "capacity_curves": capacity_curves}
    else:
        all_results = {"agent_options": agent_options, "uniform_options": uniform_options,
                       "capacity_curves": capacity_curves}

    pkl.dump(all_results,
             open(SAVE_RUN_PATH + PREFIX + 'uniform_nd_training_dynamics.pkl', 'wb'),
             protocol=pkl.HIGHEST_PROTOCOL)

    agent.save(SAVE_RUN_PATH + PREFIX + 'agent.pkl')

    with open(SAVE_RUN_PATH + PREFIX + 'config.txt', 'w') as f:
        for section, opts in [("agent_options", agent_options), ("uniform_options", uniform_options)]:
            f.write(f"{section}:\n")
            for k, v in vars(opts).items():
                display = f"array{np.asarray(v).shape}" if isinstance(v, np.ndarray) else repr(v)
                f.write(f"    {k}: {display}\n")
            f.write("\n")


def plot_training(all_nll, W_grads_norm, b_grad_norm, all_W_norms, total_losses,
                  probe_s_norm, all_sj_norm, fig_save_path):
    f, ax = plt.subplots(2, 3, figsize=(13, 8))
    ax = ax.flatten()

    ax[0].plot(all_nll)
    ax[0].set_ylabel('NLL')
    ax[0].set_xlabel('iteration')

    ax[1].plot(W_grads_norm, label='W')
    ax[1].plot(b_grad_norm, label='b')
    ax[1].set_ylabel('Grad norm')
    ax[1].set_xlabel('iteration')
    ax[1].legend(frameon=False)

    ax[2].plot(all_W_norms)
    ax[2].set_ylabel('Weight norm')
    ax[2].set_xlabel('iteration')

    ax[3].plot(total_losses)
    ax[3].set_ylabel('total loss')
    ax[3].set_xlabel('iteration')

    ax[4].plot(all_sj_norm)
    ax[4].set_ylabel('sj norm')
    ax[4].set_xlabel('iteration')

    ax[5].plot(probe_s_norm)
    ax[5].set_ylabel('probe s norm')
    ax[5].set_xlabel('iteration')

    plt.tight_layout()
    plt.savefig(fig_save_path)
    plt.close()


if __name__ == "__main__":
    main(sys.argv[1:])
