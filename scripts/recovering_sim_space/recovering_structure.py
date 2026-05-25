import os
import matplotlib.pyplot as plt
from itertools import product
from tqdm import tqdm
import copy
import sys

sys.path.append('../..')

import clsm.millers_law as millers_law
from clsm.data_generation import TorusDataset, SoundsDataGenerator
from feature_tunned_dimensions import recovering_uniform_nd
from clsm.utils import load_plot_config, check_dir
from clsm.default_options import *
import argparse
import pickle as pkl


load_plot_config()


class _Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)

    def flush(self):
        for s in self._streams:
            s.flush()


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--slurm-id', type=int, default=0
    )
    parser.add_argument(
        '--save-run-path', type=str, default="all_results/"
    )
    args = parser.parse_args(argv)
    args = vars(args)
    main_save_path = args['save_run_path']
    slurm_id = args["slurm_id"]

    """ Parameters per model """
    """ Ring sweep params """
    ring_sweep_params = {"seed": [0, 1, 2],
                         "n_updates": [100000,],
                         "learning_rate": [1e-4, ],
                         "weight_reg": [1e-4, 5e-4, 1e-3],
                         "activity_reg": [1e-4, 5e-4, 1e-3],
                         "save_all_data": [False, ],
                         }

    """ Helix sweep params """
    helix_sweep_params = {"seed": [0, 1, 2],#, 1, 2],
                          "n_updates": [500000,],#, ],
                          "learning_rate": [1e-4, ],
                          "weight_reg": [1e-7, ],
                          "activity_reg": [0.0, 1e-6],#], 5e-4, 1e-3],
                          "save_all_data": [False, ],
                          "octave_fraction": [0.5, 0.7],
                          "height_weight": [1 / 12, 0.25]
                          }

    """ Torus sweep params """
    torus_sweep_params = {"seed": [0, 1, 2],
                          "n_updates": [500000,],#, ],
                          "learning_rate": [1e-4, ],
                          "weight_reg": [0.0, 1e-6, 1e-4],
                          "activity_reg": [1e-6, 5e-4, 1e-3],
                          "save_all_data": [False, ],
                          }

    """ Uniform ND sweep params """
    uniform_nd_sweep_params = {"seed": [1, 2, 3, 4, 5, 6, 7],
                               "n_updates": [500000,],
                               "learning_rate": [1e-4],
                               "weight_reg": [0.0, 1e-2, 1e-4],
                               "activity_reg": [1e-2, 0.0, ],
                               "n_latent_dim": [2,],
                               "save_all_data": [False],
                               }

    simulation_sweep = {#"recovering_ring": ring_sweep_params,
                        #"recovering_helix": helix_sweep_params,
                        #"recovering_torus": torus_sweep_params,
                        "recovering_uniform_nd": uniform_nd_sweep_params}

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
    #for configuration in configuration_list:
    #    print("Configuration : ", configuration)
    run_config = configuration_list[slurm_id]
    run_config["slurm_id"] = slurm_id

    print(run_config, len(configuration_list))

    # if run_config["experiment"] == "recovering_ring":
    #     run_save_path = main_save_path + run_config["experiment"] + "/"
    #     recovering_ring(save_run_path=run_save_path, **run_config)
    # elif run_config["experiment"] == "recovering_helix":
    #     run_save_path = main_save_path + run_config["experiment"] + "/"
    #     recovering_helix(save_run_path=run_save_path, **run_config)
    # elif run_config["experiment"] == "recovering_torus":
    #     run_save_path = main_save_path + run_config["experiment"] + "/"
    #     recovering_torus(save_run_path=run_save_path, **run_config)
    # elif run_config["experiment"] == "recovering_uniform_nd":
    #     run_save_path = main_save_path + run_config["experiment"] + "/"
    #     recovering_uniform_nd(save_run_path=run_save_path, **run_config)
    # else:
    #     print("Unknown experiment")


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

def recovering_torus(save_run_path, seed=2, save_every_n_steps=20, n_updates=500000, learning_rate=1e-4,
                     weight_reg=0.0, activity_reg=1e-6, initial_beta=15.0,
                     oversample_seam=True, seam_fraction=0.9, seam_width=0.5,
                     dim_radii=None, obs_dim=50, sim_space_dim=3, save_all_data=False, **kwargs):

    if dim_radii is None:
        dim_radii = [2.0, 1.0]

    SAVE_RUN_PATH = save_run_path
    check_dir(SAVE_RUN_PATH)
    SLURM_ID = kwargs["slurm_id"]
    PREFIX = f"id{SLURM_ID}_"

    # _log_file = open(SAVE_RUN_PATH + PREFIX + 'log.txt', 'w')
    # _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    # sys.stdout = _Tee(_orig_stdout, _log_file)
    # sys.stderr = _Tee(_orig_stderr, _log_file)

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

    torus_options = copy.deepcopy(default_data_options)
    torus_options.relevant_features = 2
    torus_options.n_latent_dim = 2
    torus_options.extra_features = 0
    torus_options.pairs_of_feature_cov = np.array([0.0])
    torus_options.use_hypersphere = False
    torus_options.dim_radii = dim_radii
    torus_options.oversample_seam = oversample_seam
    torus_options.seam_fraction = seam_fraction
    torus_options.seam_width = seam_width
    torus_options.obs_dim = obs_dim
    torus_options.decoder_weights = np.random.normal(size=(torus_options.obs_dim, torus_options.n_latent_dim))
    torus_options.decoder_bias = np.random.normal(loc=0.5, size=(torus_options.obs_dim))

    dataset = TorusDataset(torus_options)
    dataset.print_attribute_shapes()

    agent_options = copy.deepcopy(default_agent_options)
    agent_options.similarity_space_dim = sim_space_dim
    agent_options.encoder_weights = np.random.normal(
        size=(agent_options.similarity_space_dim, torus_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim)) * default_agent_options.weight_scale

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
        size=(agent_options.similarity_space_dim, torus_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim)) * default_agent_options.weight_scale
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

    uni_latent, uni_obs = dataset.sample_uniform_latent(points_per_dim=100)
    uni_proj_before = np.array(agent_before.encode(uni_obs))
    uni_proj_after = np.array(agent.encode(uni_obs))

    phi_vals = uni_latent[:, 0]
    colors = plt.cm.hsv(phi_vals / (2 * np.pi))
    latent_3d = dataset.latent_to_3d(uni_latent)

    fig = plt.figure(figsize=(15, 5))

    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    ax1.scatter(latent_3d[:, 0], latent_3d[:, 1], latent_3d[:, 2], c=colors, s=10, linewidths=0)
    ax1.set_xlabel('x'); ax1.set_ylabel('y'); ax1.set_zlabel('z')
    ax1.set_title(f'Latent space (torus, R={dim_radii[0]}, r={dim_radii[1]})')

    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    ax2.scatter(uni_proj_before[:, 0], uni_proj_before[:, 1], uni_proj_before[:, 2],
                c=colors, s=10, linewidths=0)
    ax2.set_xlabel('Dim 1'); ax2.set_ylabel('Dim 2'); ax2.set_zlabel('Dim 3')
    ax2.set_title('Similarity space — before')

    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    ax3.scatter(uni_proj_after[:, 0], uni_proj_after[:, 1], uni_proj_after[:, 2],
                c=colors, s=10, linewidths=0)
    ax3.set_xlabel('Dim 1'); ax3.set_ylabel('Dim 2'); ax3.set_zlabel('Dim 3')
    ax3.set_title('Similarity space — after')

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
        axes[row_idx, 0].set_title(f'{label} — Identification')
        axes[row_idx, 1].set_title(f'{label} — Generalization')
        axes[row_idx, 0].set_ylabel('Average Identification Prob')
        axes[row_idx, 1].set_ylabel('Average Generalization Prob')
        axes[row_idx, 0].legend(frameon=False)
        axes[row_idx, 1].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel(r'Generalization decay rate $\beta$')
    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "capacity_curves.png")
    plt.close()

    training_results = [total_losses, all_nll, W_grads_norm, b_grad_norm, all_Ws, all_bs, all_W_norms, probe_s_norm, all_sj_norm]
    capacity_curves = {"before_learning_id_probs": before_learning_id_probs,
                       "after_learning_id_probs": after_learning_id_probs,
                       "before_learning_gen_probs": before_learning_gen_probs,
                       "after_learning_gen_probs": after_learning_gen_probs,
                       "beta_range": beta_range}
    short_results = []
    for res in training_results:
        short_results.append(res[::SAVE_EVERY_N_STEPS])

    if SAVE_ALL_DATA:
        all_results = {"agent_options": agent_options, "torus_options": torus_options,
                       "training_results": training_results, "capacity_curves": capacity_curves}
    else:
        all_results = {"agent_options": agent_options, "torus_options": torus_options,
                       "capacity_curves": capacity_curves}

    pkl.dump(all_results,
             open(SAVE_RUN_PATH + PREFIX + 'torus_recovery_training_dynamics.pkl', 'wb'), protocol=pkl.HIGHEST_PROTOCOL)

    agent.save(SAVE_RUN_PATH + PREFIX + 'agent.pkl')

    with open(SAVE_RUN_PATH + PREFIX + 'config.txt', 'w') as f:
        for section, opts in [("agent_options", agent_options), ("torus_options", torus_options)]:
            f.write(f"{section}:\n")
            for k, v in vars(opts).items():
                display = f"array{np.asarray(v).shape}" if isinstance(v, np.ndarray) else repr(v)
                f.write(f"    {k}: {display}\n")
            f.write("\n")

    # sys.stdout = _orig_stdout
    # sys.stderr = _orig_stderr
    # _log_file.close()


def recovering_helix(save_run_path, seed=4, save_every_n_steps=20, n_updates=500000, learning_rate=1e-4,
                     weight_reg=1e-7, activity_reg=1e-6, initial_beta=30.0,
                     n_min=0.0, n_max=48.0, chroma_weight=1.0, height_weight=1/12,
                     oversample_octave=True, octave_fraction=0.9, octave_width=1.0,
                     obs_dim=50, sim_space_dim=3, save_all_data=False, **kwargs):

    SAVE_RUN_PATH = save_run_path
    check_dir(SAVE_RUN_PATH)
    SLURM_ID = kwargs["slurm_id"]
    PREFIX = f"id{SLURM_ID}_"

    # _log_file = open(SAVE_RUN_PATH + PREFIX + 'log.txt', 'w')
    # _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    # sys.stdout = _Tee(_orig_stdout, _log_file)
    # sys.stderr = _Tee(_orig_stderr, _log_file)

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

    helix_options = copy.deepcopy(default_data_options)
    helix_options.n_min = n_min
    helix_options.n_max = n_max
    helix_options.chroma_weight = chroma_weight
    helix_options.height_weight = height_weight
    helix_options.oversample_octave = oversample_octave
    helix_options.octave_fraction = octave_fraction
    helix_options.octave_width = octave_width
    helix_options.relevant_features = 1
    helix_options.n_latent_dim = 1
    helix_options.extra_features = 0
    helix_options.pairs_of_feature_cov = np.array([])
    helix_options.use_hypersphere = False
    helix_options.obs_dim = obs_dim
    helix_options.decoder_weights = np.random.normal(size=(helix_options.obs_dim, helix_options.n_latent_dim))
    helix_options.decoder_bias = np.random.normal(loc=0.5, size=(helix_options.obs_dim))

    dataset = SoundsDataGenerator(helix_options)
    dataset.print_attribute_shapes()

    agent_options = copy.deepcopy(default_agent_options)
    agent_options.similarity_space_dim = sim_space_dim
    agent_options.encoder_weights = np.random.normal(
        size=(agent_options.similarity_space_dim, helix_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim)) * default_agent_options.weight_scale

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
        size=(agent_options.similarity_space_dim, helix_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(
        loc=0.5, size=(agent_options.similarity_space_dim)) * default_agent_options.weight_scale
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

    uni_latent, uni_obs = dataset.sample_uniform_latent(points_per_dim=100)
    uni_proj_before = np.array(agent_before.encode(uni_obs))
    uni_proj_after = np.array(agent.encode(uni_obs))

    latent_vals = uni_latent[:, 0]
    norm_vals = (latent_vals - latent_vals.min()) / (latent_vals.max() - latent_vals.min())
    colors = plt.cm.viridis(norm_vals)

    fig = plt.figure(figsize=(15, 5))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.scatter(latent_vals, np.zeros_like(latent_vals), c=colors, s=30, linewidths=0)
    for oct_n in range(0, int(dataset.n_max) + 1, 12):
        ax1.axvline(oct_n, color='gray', lw=0.8, alpha=0.4)
    ax1.set_xlabel('Note number (semitones)')
    ax1.set_xlim(dataset.n_min, dataset.n_max)
    ax1.set_xticks(range(0, int(dataset.n_max) + 1, 12))
    ax1.set_xticklabels([f'oct {i}' for i in range(int(dataset.n_max) // 12 + 1)])
    ax1.set_yticks([])
    ax1.set_title('Latent space')

    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    ax2.scatter(uni_proj_before[:, 0], uni_proj_before[:, 1], uni_proj_before[:, 2],
                c=colors, s=20, linewidths=0)
    ax2.set_xlabel('Dim 1'); ax2.set_ylabel('Dim 2'); ax2.set_zlabel('Dim 3')
    ax2.set_title('Similarity space — before')

    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    ax3.scatter(uni_proj_after[:, 0], uni_proj_after[:, 1], uni_proj_after[:, 2],
                c=colors, s=20, linewidths=0)
    ax3.set_xlabel('Dim 1'); ax3.set_ylabel('Dim 2'); ax3.set_zlabel('Dim 3')
    ax3.set_title('Similarity space — after')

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
        axes[row_idx, 0].set_title(f'{label} — Identification')
        axes[row_idx, 1].set_title(f'{label} — Generalization')
        axes[row_idx, 0].set_ylabel('Average Identification Prob')
        axes[row_idx, 1].set_ylabel('Average Generalization Prob')
        axes[row_idx, 0].legend(frameon=False)
        axes[row_idx, 1].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel(r'Generalization decay rate $\beta$')
    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "capacity_curves.png")
    plt.close()

    training_results = [total_losses, all_nll, W_grads_norm, b_grad_norm, all_Ws, all_bs, all_W_norms, probe_s_norm, all_sj_norm]
    capacity_curves = {"before_learning_id_probs": before_learning_id_probs,
                       "after_learning_id_probs": after_learning_id_probs,
                       "before_learning_gen_probs": before_learning_gen_probs,
                       "after_learning_gen_probs": after_learning_gen_probs,
                       "beta_range": beta_range}
    short_results = []
    for res in training_results:
        short_results.append(res[::SAVE_EVERY_N_STEPS])

    if SAVE_ALL_DATA:
        all_results = {"agent_options": agent_options, "helix_options": helix_options,
                       "training_results": training_results, "capacity_curves": capacity_curves}
    else:
        all_results = {"agent_options": agent_options, "helix_options": helix_options,
                       "capacity_curves": capacity_curves}

    pkl.dump(all_results,
             open(SAVE_RUN_PATH + PREFIX + 'helix_recovery_training_dynamics.pkl', 'wb'), protocol=pkl.HIGHEST_PROTOCOL)

    agent.save(SAVE_RUN_PATH + PREFIX + 'agent.pkl')

    with open(SAVE_RUN_PATH + PREFIX + 'config.txt', 'w') as f:
        for section, opts in [("agent_options", agent_options), ("helix_options", helix_options)]:
            f.write(f"{section}:\n")
            for k, v in vars(opts).items():
                display = f"array{np.asarray(v).shape}" if isinstance(v, np.ndarray) else repr(v)
                f.write(f"    {k}: {display}\n")
            f.write("\n")

    # sys.stdout = _orig_stdout
    # sys.stderr = _orig_stderr
    # _log_file.close()


def recovering_ring(save_run_path, seed=2, save_every_n_steps=20, n_updates=100000, learning_rate=1e-4,
                    weight_reg=0.000005, activity_reg=0.001, initial_beta=10.0, oversample_seam=True,
                    seam_fraction=0.5, seam_width=0.5, save_all_data=False, **kwargs):

    SAVE_RUN_PATH = save_run_path
    check_dir(SAVE_RUN_PATH)
    SLURM_ID = kwargs["slurm_id"]
    PREFIX = f"id{SLURM_ID}_"

    # _log_file = open(SAVE_RUN_PATH + PREFIX + 'log.txt', 'w')
    # _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    # sys.stdout = _Tee(_orig_stdout, _log_file)
    # sys.stderr = _Tee(_orig_stderr, _log_file)

    SAVE_EVERY_N_STEPS = save_every_n_steps
    N_UPDATES = n_updates
    LEARNING_RATE = learning_rate
    WEIGHT_REG = weight_reg
    ACTIVITY_REG = activity_reg
    INITIAL_BETA = initial_beta
    OVERSAMPLE_SEAM = oversample_seam
    SEAM_FRACTION = seam_fraction
    SEAM_WIDTH = seam_width
    SEED = seed
    SAVE_ALL_DATA = save_all_data


    np.random.seed(SEED)
    default_agent_options.seed = SEED
    default_data_options.seed = SEED

    torus_options = copy.deepcopy(default_data_options)
    torus_options.relevant_features = 1
    torus_options.n_latent_dim = 1
    torus_options.extra_features = 0
    torus_options.pairs_of_feature_cov = np.array([])  # uniform sampling for now
    torus_options.use_hypersphere = False
    default_data_options.obs_dim = 30
    torus_options.decoder_weights = np.random.normal(size=(torus_options.obs_dim, torus_options.n_latent_dim))
    torus_options.decoder_bias = np.random.normal(loc=0.5, size=(torus_options.obs_dim))
    torus_options.oversample_seam = OVERSAMPLE_SEAM  # TorusDataset: oversample probe-near-seam trials
    torus_options.seam_fraction = SEAM_FRACTION  # Fraction of batch that are seam-crossing trials
    torus_options.seam_width = SEAM_WIDTH # Width of seam region (same units as torus_period)

    dataset = TorusDataset(torus_options)
    dataset.print_attribute_shapes()

    agent_options = copy.deepcopy(default_agent_options)

    agent_options.similarity_space_dim = 2
    agent_options.encoder_weights = np.random.normal(size=(agent_options.similarity_space_dim,
                                                           torus_options.obs_dim)) * default_agent_options.weight_scale
    agent_options.encoder_bias = np.random.normal(loc=0.5,
                                                  size=(
                                                      agent_options.similarity_space_dim)) * default_agent_options.weight_scale

    agent = millers_law.SimSpaceAgent(agent_options)

    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()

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

            # Identification: probe is the first stimulus, correct answer is always index 0
            id_probe = obs_stim[:, 0, :]
            id_closest_to_probe = np.zeros_like(closest_to_probe)
            id_closest_to_probe[:, 0] = 1
            id_prob = agent.batch_gen_prob(id_probe, obs_stim, id_closest_to_probe)

            # Generalization: probe is a new sample, correct answer from toroidal distance
            gen_prob = agent.batch_gen_prob(obs_probe, obs_stim, closest_to_probe)

            noise_id_prob.append(np.mean(id_prob))
            noise_gen_prob.append(np.mean(gen_prob))

        all_id_probs.append(noise_id_prob)
        all_gen_probs.append(noise_gen_prob)

    before_learning_id_probs = np.copy(all_id_probs)
    before_learning_gen_probs = np.copy(all_gen_probs)

    agent_options = copy.deepcopy(default_agent_options)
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
    uni_proj_before = np.array(agent_before.encode(uni_obs))  # (N, 2)
    uni_proj_after = np.array(agent.encode(uni_obs))

    latent_vals = uni_latent[:, 0]          # (N,) in [0, 2π)
    colors = plt.cm.hsv(latent_vals / dataset.torus_period)   # circular colormap

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # --- Panel 1: latent space (1D → horizontal line) ---
    ax = axes[0]
    ax.scatter(latent_vals, np.zeros_like(latent_vals), c=colors, s=25, linewidths=0)
    ax.set_xlabel('Latent value')
    ax.set_xlim(0, dataset.torus_period)
    ax.set_xticks([0, np.pi, 2 * np.pi])
    ax.set_xticklabels(['0', 'π', '2π'])
    ax.set_yticks([])
    ax.set_title('Latent space')

    # --- Panel 2: similarity space before learning ---
    ax = axes[1]
    ax.scatter(uni_proj_before[:, 0], uni_proj_before[:, 1], c=colors, s=25, linewidths=0)
    ax.set_xlabel('Dim 1')
    ax.set_ylabel('Dim 2')
    ax.set_title('Similarity space — before')
    #ax.set_aspect('equal')

    # --- Panel 3: similarity space after learning ---
    ax = axes[2]
    ax.scatter(uni_proj_after[:, 0], uni_proj_after[:, 1], c=colors, s=25, linewidths=0)
    ax.set_xlabel('Dim 1')
    ax.set_ylabel('Dim 2')
    ax.set_title('Similarity space — after')
    #ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "representations.png")
    plt.close()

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

            # Identification: probe is the first stimulus, correct answer is always index 0
            id_probe = obs_stim[:, 0, :]
            id_closest_to_probe = np.zeros_like(closest_to_probe)
            id_closest_to_probe[:, 0] = 1
            id_prob = agent.batch_gen_prob(id_probe, obs_stim, id_closest_to_probe)

            # Generalization: probe is a new sample, correct answer from toroidal distance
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
        (after_learning_id_probs, after_learning_gen_probs, 'After learning'),
    ]

    for row_idx, (id_probs, gen_probs, label) in enumerate(rows):
        for i, noise_level in enumerate(noise_levels):
            axes[row_idx, 0].plot(beta_range, id_probs[i],
                                  label=r'$\Delta$=' + str(noise_level))
            axes[row_idx, 1].plot(beta_range, gen_probs[i],
                                  label=r'$\Delta$=' + str(noise_level))

        axes[row_idx, 0].set_title(f'{label} — Identification')
        axes[row_idx, 1].set_title(f'{label} — Generalization')
        axes[row_idx, 0].set_ylabel('Average Identification Prob')
        axes[row_idx, 1].set_ylabel('Average Generalization Prob')
        axes[row_idx, 0].legend(frameon=False)
        axes[row_idx, 1].legend(frameon=False)

    for ax in axes[1]:
        ax.set_xlabel(r'Generalization decay rate $\beta$')

    plt.tight_layout()
    plt.savefig(SAVE_RUN_PATH + PREFIX + "capacity_curves.png")
    plt.close()

    training_results = [total_losses, all_nll, W_grads_norm, b_grad_norm, all_Ws, all_bs, all_W_norms, probe_s_norm, all_sj_norm]
    capacity_curves = {"before_learning_id_probs": before_learning_id_probs,
                       "after_learning_id_probs": after_learning_id_probs,
                       "before_learning_gen_probs": before_learning_gen_probs,
                       "after_learning_gen_probs": after_learning_gen_probs,
                       "beta_range": beta_range,}
    short_results = []
    for res in training_results:
        short_results.append(res[::SAVE_EVERY_N_STEPS])

    if SAVE_ALL_DATA:
        all_results = {"agent_options": agent_options,
                       "torus_options": torus_options,
                       "training_results": training_results,
                       "capacity_curves": capacity_curves,}
    else:
        all_results = {"agent_options": agent_options,
                       "torus_options": torus_options,
                       "capacity_curves": capacity_curves,}

    pkl.dump(all_results,
         open(SAVE_RUN_PATH + PREFIX + 'torus_recovery_training_dynamics.pkl', 'wb'), protocol=pkl.HIGHEST_PROTOCOL)

    agent.save(SAVE_RUN_PATH + PREFIX + 'agent.pkl')

    with open(SAVE_RUN_PATH + PREFIX + 'config.txt', 'w') as f:
        for section, opts in [("agent_options", agent_options), ("torus_options", torus_options)]:
            f.write(f"{section}:\n")
            for k, v in vars(opts).items():
                display = f"array{np.asarray(v).shape}" if isinstance(v, np.ndarray) else repr(v)
                f.write(f"    {k}: {display}\n")
            f.write("\n")

    # sys.stdout = _orig_stdout
    # sys.stderr = _orig_stderr
    # _log_file.close()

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