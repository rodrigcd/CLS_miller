from clsm.data_generation import *
from clsm.utils import Options, load_plot_config
import clsm.decoder_encoder as decoder_encoder
from clsm.millers_law import StimulusMatchingAgent

def main():
    data_options = Options()
    data_options.seed = 0

    # Relevant feature space parameters
    data_options.n_latent_dim = 4
    data_options.relevant_features = 2
    data_options.single_feature_var = 1.0
    data_options.pairs_of_feature_cov = np.array([0.8])
    data_options.feature_lim_tolerance = 4 * data_options.single_feature_var

    # Extra features space parameters
    data_options.extra_features = data_options.n_latent_dim - data_options.relevant_features
    data_options.extra_features_map_size = 200
    data_options.noise_map_correlation = 5.0
    data_options.extra_feature_variance = 1.0

    # Observation space parameters
    data_options.obs_dim = 20
    data_options.decoder_func = decoder_encoder.batch_relu_decoder
    data_options.decoder_weights = np.random.normal(size=(data_options.obs_dim, data_options.n_latent_dim))
    data_options.decoder_bias = np.random.normal(loc=0.5, size=(data_options.obs_dim))

    # Outlier parameters
    data_options.n_high_freq_objects = 3  # Number of points being oversampled
    data_options.high_freq_objects_spread = 0.05  # Spread of the oversampled points
    data_options.proportion_of_outlier_trials = 0.0  # Proportion of trials that are outliers

    # Other parameters  (we probably don't need this one)
    data_options.dataset_size = 10000
    data_options.batch_size = 128
    data_options.objects_per_trial = 5

    dataset = LatentFeatureDataset(data_options)

    agent_options = Options()

    # Inference parameters
    agent_options.decision_noise = 0.1
    agent_options.n_objects_per_trial = data_options.objects_per_trial
    agent_options.betas_per_coord = 200
    agent_options.initial_beta = 14.0
    agent_options.stimulus_range = (0, 5)

    # Encoder parameters
    agent_options.similarity_space_dim = 1
    agent_options.encoder_weights = np.random.normal(size=(agent_options.similarity_space_dim,
                                                           data_options.obs_dim))
    agent_options.encoder_bias = np.random.normal(loc=0.5,
                                                  size=(agent_options.similarity_space_dim))

    agent = StimulusMatchingAgent(agent_options)

    obs_probe, obs_stim, latent_probe, latent_stim, closest_to_probe = dataset.sample_batch()
    batch_gen_prob = agent.batch_gen_prob(obs_probe, obs_stim,
                                          closest_to_probe)


if __name__ == '__main__':
    main()