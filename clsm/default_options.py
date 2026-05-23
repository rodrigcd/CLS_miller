from clsm.utils import Options
import numpy as np
#from clsm.millers_law import batch_relu_decoder
#import clsm.decoder_encoder as decoder_encoder

default_data_options = Options()
default_data_options.seed = 0
np.random.seed(default_data_options.seed)

# Relevant feature space parameters
default_data_options.n_latent_dim = 2
default_data_options.relevant_features = 2
default_data_options.single_feature_var = 1.0
default_data_options.pairs_of_feature_cov = np.array([0.8])
default_data_options.feature_lim_tolerance = 4 * default_data_options.single_feature_var
default_data_options.use_hypersphere = False

# Extra features space parameters
default_data_options.extra_features = default_data_options.n_latent_dim - default_data_options.relevant_features
default_data_options.extra_features_map_size = 200
default_data_options.noise_map_correlation = 3.0
default_data_options.extra_feature_variance = 1.0

# Observation space parameters
default_data_options.obs_dim = 20
#default_data_options.decoder_func = batch_relu_decoder
default_data_options.decoder_weights = np.random.normal(size=(default_data_options.obs_dim, default_data_options.n_latent_dim))
default_data_options.decoder_bias = np.random.normal(loc=0.5, size=(default_data_options.obs_dim))

# Outlier parameters
default_data_options.n_high_freq_objects = 0 # Number of points being oversampled
default_data_options.high_freq_objects_spread = 0.05  # Spread of the oversampled points
default_data_options.proportion_of_outlier_trials = 0.0  # Proportion of trials that are outliers
# SoundsDataGenerator parameters
default_data_options.n_min         = 0.0    # Lowest note number (semitones)
default_data_options.n_max         = 36.0   # Highest note number (3 octaves above n_min)
default_data_options.n_min             = 0.0    # SoundsDataGenerator: lowest note number
default_data_options.n_max             = 36.0   # SoundsDataGenerator: highest note number (3 oct)
default_data_options.chroma_weight     = 1.0    # Weight of circular chroma component
default_data_options.height_weight     = 1/12   # Weight of linear height component per semitone
default_data_options.oversample_octave = False  # SoundsDataGenerator: oversample octave-apart trials
default_data_options.octave_fraction   = 0.3    # Fraction of batch that are octave trials
default_data_options.octave_width      = 0.5    # Semitone tolerance around the octave target

default_data_options.oversample_seam = False  # TorusDataset: oversample probe-near-seam trials
default_data_options.seam_fraction   = 0.3    # Fraction of batch that are seam-crossing trials
default_data_options.seam_width      = 0.5    # Width of seam region (same units as torus_period)
default_data_options.dim_radii       = None   # TorusDataset: per-dim radii for distance scaling + 3-D viz (e.g. [R, r])

# Other parameters  (we probably don't need this one)
default_data_options.dataset_size = 10000
default_data_options.batch_size = 1024
default_data_options.objects_per_trial = 5


default_agent_options = Options()

# Inference parameters
default_agent_options.seed = default_data_options.seed
default_agent_options.decision_noise = 0.01
default_agent_options.n_objects_per_trial = default_data_options.objects_per_trial
default_agent_options.period = None    # FixedSimSpaceAgent: period for wrapped distance (None = Euclidean)
default_agent_options.sigma  = 0.0    # FixedSimSpaceAgent: std-dev of measurement noise on (si - sj)
default_agent_options.betas_per_coord = 50
default_agent_options.beta_regularization = 0.01
default_agent_options.initial_beta = 15.0
default_agent_options.stimulus_range = (0, 3)
default_agent_options.beta_tolerance = 0.05  # Percentage of edge space in beta support

# Encoder parameters
default_agent_options.similarity_space_dim = 2
default_agent_options.weight_scale = 0.1
default_agent_options.encoder_weights = np.random.normal(size=(default_agent_options.similarity_space_dim,
                                                       default_data_options.obs_dim)) * default_agent_options.weight_scale
default_agent_options.encoder_bias = np.random.normal(loc=0.5,
                                              size=(default_agent_options.similarity_space_dim)) * default_agent_options.weight_scale
default_agent_options.beta_learning_rate = 1.0
default_agent_options.W_b_learning_rate = 0.005
default_agent_options.weight_reg = 0.005
default_agent_options.activity_reg = 0.0
default_agent_options.use_adam_update = False
default_agent_options.n_updates = 20000
default_agent_options.save_beta_every = 2000