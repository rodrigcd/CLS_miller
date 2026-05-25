from tqdm import tqdm
import copy

import clsm.millers_law as millers_law
from clsm.data_generation import LatentFeatureDataset
from clsm.utils import Options, load_plot_config, check_dir
from clsm.default_options import *
import argparse
import sys, os
import pickle

def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--slurm-id', type=int, default=0
    )
    parser.add_argument(
        '--seed', type=int, default=0
    )
    parser.add_argument(
        '--save-dir', type=str, default='./cogsci/'
    )
    args = parser.parse_args(argv)
    args = vars(args)
    slurm_id = args["slurm_id"]
    seed = args["seed"]
    save_dir = args["save_dir"]

    check_dir(save_dir)

    np.random.seed(seed)

    data_options = copy.deepcopy(default_data_options)
    agent_options = copy.deepcopy(default_agent_options)
    data_options.seed = seed

    agent_options.n_updates = 20000
    agent_options.save_beta_every = 2000

    """ Setup experiments """
    if slurm_id == 0:
        # Default training
        experiment_name = "d2_to_d2_no_outlier_no_corr"
        data_options.pairs_of_feature_cov = np.array([0.0])

    elif slurm_id == 1:
        experiment_name = "d2_to_d2_no_outlier_some_corr"
        data_options.pairs_of_feature_cov = np.array([0.8])

    elif slurm_id == 2:
        experiment_name = "d2_to_d2_no_outlier_full_corr"
        data_options.pairs_of_feature_cov = np.array([1.0])

    elif slurm_id == 3:
        experiment_name = "d2_to_d2_circular"
        data_options.pairs_of_feature_cov = np.array([0.0])
        data_options.use_hypersphere = True

    elif slurm_id == 4:
        experiment_name = "d3_to_d2_high_freq"
        data_options.n_latent_dim = 3
        data_options.relevant_features = 2
        data_options.extra_features = data_options.n_latent_dim - data_options.relevant_features
        data_options.decoder_weights = np.random.normal(
            size=(data_options.obs_dim, data_options.n_latent_dim))
        data_options.decoder_bias = np.random.normal(loc=0.5, size=(data_options.obs_dim))

        # Adding outliers
        data_options.n_high_freq_objects = 5  # Number of points being oversampled
        data_options.high_freq_objects_spread = 0.05  # Spread of the oversampled points
        data_options.proportion_of_outlier_trials = 0.3  # Proportion of trials that are outliers

    elif slurm_id == 5:
        experiment_name = "d3_to_d3_high_freq"
        data_options.n_latent_dim = 3
        data_options.relevant_features = 2
        data_options.extra_features = data_options.n_latent_dim - data_options.relevant_features
        data_options.decoder_weights = np.random.normal(
            size=(data_options.obs_dim, data_options.n_latent_dim))
        data_options.decoder_bias = np.random.normal(loc=0.5, size=(data_options.obs_dim))

        agent_options.similarity_space_dim = 3
        agent_options.betas_per_coord = 20
        agent_options.encoder_weights = np.random.normal(size=(agent_options.similarity_space_dim,
                                                               default_data_options.obs_dim))
        agent_options.encoder_bias = np.random.normal(loc=0.5,
                                                      size=(agent_options.similarity_space_dim))

        # Adding outliers
        data_options.n_high_freq_objects = 5  # Number of points being oversampled
        data_options.high_freq_objects_spread = 0.05  # Spread of the oversampled points
        data_options.proportion_of_outlier_trials = 0.3  # Proportion of trials that are outliers

    else:
        print("Unknown slurm id: {}".format(slurm_id))
        return

    # Initialize everything
    dataset = LatentFeatureDataset(data_options)

    if slurm_id == 4 or slurm_id == 5:
        dataset.outlier_centroids = np.stack(
            [np.arange(start=-2.0, stop=3.0, step=1),
             -1 * np.arange(start=-2.0, stop=3.0, step=1)],
            axis=-1)

    agent = millers_law.StimulusMatchingAgent(agent_options)
    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()
    agent.adjust_beta_range(obs_probe)

    # Generate standard curves before
    before_learning_id_prob, before_learning_gen_prob, beta_range, noise_levels = id_gen_curves(agent, dataset)

    # Training loop
    all_nll = []
    W_grads_norm = []
    b_grad_norm = []
    beta_grad_norm = []

    all_Ws = []
    all_bs = []
    some_betas = []
    some_beta_support = []

    for i in tqdm(range(agent_options.n_updates)):
        obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()
        nll, W_grad, b_grad, beta_grad = agent.update(obs_probe, obs_stim, closest_to_probe)
        all_nll.append(np.array(nll))
        W_grads_norm.append(np.linalg.norm(W_grad))
        b_grad_norm.append(np.linalg.norm(b_grad))
        beta_grad_norm.append(np.linalg.norm(beta_grad))
        all_Ws.append(np.array(agent.W))
        all_bs.append(np.array(agent.b))
        if i % agent_options.save_beta_every == 0:
            some_betas.append(np.array(agent.beta))
            some_beta_support.append(np.array(agent.beta_s_range))

    some_betas.append(np.array(agent.beta))
    some_beta_support.append(np.array(agent.beta_s_range))

    # Generate standard curves before
    after_learning_id_prob, after_learning_gen_prob, beta_range, noise_levels = id_gen_curves(agent, dataset)

    all_results = {"agent_options": agent_options,
                   "data_options": data_options,
                   "all_nll": all_nll,
                   "W_grads_norm": W_grads_norm,
                   "b_grad_norm": b_grad_norm,
                   "beta_grad_norm": beta_grad_norm,
                   "all_Ws": all_Ws,
                   "all_bs": all_bs,
                   "betas": some_betas,
                   "beta_support": some_beta_support,
                   "beta_range": beta_range,
                   "noise_levels": noise_levels,
                   "before_learning_id_prob": before_learning_id_prob,
                   "before_learning_gen_prob": before_learning_gen_prob,
                   "after_learning_id_prob": after_learning_id_prob,
                   "after_learning_gen_prob": after_learning_gen_prob,}

    file_path = os.path.join(save_dir, experiment_name + "_seed_" + str(seed) + ".pkl")
    pickle.dump(all_results, open(file_path, "wb"), protocol=pickle.HIGHEST_PROTOCOL)


def id_gen_curves(agent_, dataset_):

    agent = copy.deepcopy(agent_)
    dataset = copy.deepcopy(dataset_)

    beta_range = np.linspace(1, 101, 200)
    noise_levels = [0.001, 0.005, 0.01]

    all_id_probs = []
    all_gen_probs = []

    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()

    for noise_level in noise_levels:
        noise_id_prob = []
        noise_gen_prob = []
        for beta in beta_range:
            agent.replace_attribute("initial_beta", beta)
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

    return all_id_probs, all_gen_probs, beta_range, noise_levels


if __name__ == "__main__":
    main(sys.argv[1:])





