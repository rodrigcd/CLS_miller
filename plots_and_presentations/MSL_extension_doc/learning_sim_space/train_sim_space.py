"""Training runs for the chapter "Learning a similarity space" (learning_sim_space.ipynb).

Every training run used by the chapter's figures is made here; the notebook only loads the results and
evaluates them. The notebook also imports CFG, SNAPSHOT_EVERY and INIT_SCALES from this file, so the
settings in the tables always match the runs.

Runs
----
sheet   2D sheet, the Cosyne 2027 run (Figures 1 and 2)                   -> sheet_2d_run.pkl
scales  the same 2D sheet trained from INIT_SCALES initial encoder scales  -> sheet_2d_init_scales_run.pkl
        (Figure 3). Every run starts from the draw of the sheet run multiplied by sigma0 / CFG['weight_scale'],
        and sees the same training batches. sigma0 = CFG['weight_scale'] is the sheet run itself.

Usage (from any directory)
--------------------------
    python train_sim_space.py                  # train every run that is missing or out of date
    python train_sim_space.py --only scales    # one group of runs: sheet | scales
    python train_sim_space.py --retrain        # retrain even if an up-to-date result exists

The sheet run reproduces the Cosyne run bit for bit (PDP_meeting/feature_tunned_dimensions.ipynb); when that
run's pickle is available the script prints the comparison.
"""
import argparse
import copy
import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.append(ROOT)
import clsm.millers_law as millers_law                                            # noqa: E402
from clsm.data_generation import UniformNDDataset                                 # noqa: E402
# NB: importing default_options seeds numpy with 0 and draws the default encoder weights. The Cosyne run trained
# exactly those weights, so this module must be imported before anything else draws from numpy (fresh process/kernel).
from clsm.default_options import default_agent_options, default_data_options      # noqa: E402

# ── settings of the training runs ──────────────────────────────────────────────────────────────────────────────
CFG = dict(
    # ── latent structure ───────────────────────────────────────────────
    seed               = 4,            # data / decoder seed (notebook_seed in the original)
    n_latent_dim       = 2,
    latent_period      = 2 * np.pi,    # latent coordinates live in [0, 2π)^2
    latent_corr        = 0.0,          # correlation between latent features
    extra_features     = 0,
    # ── observation map  x = tanh(A z + c) ────────────────────────────
    obs_dim            = 20,
    decoder_w_std      = 1.0,          # A_ij ~ N(0, 1)
    decoder_b_mean     = 0.5,          # c_i  ~ N(0.5, 1)
    # ── trials ────────────────────────────────────────────────────────
    items_per_trial    = 5,            # K stored items, plus one probe
    batch_size         = 1024,
    # ── agent (encoder + choice rule) ─────────────────────────────────
    sim_dim            = 2,
    encoder_seed       = 0,            # encoder init comes from default_options (seeded with 0 on import)
    weight_scale       = 0.1,          # W ~ 0.1 N(0, 1),  b ~ 0.1 N(0.5, 1)
    beta               = 15.0,         # fixed generalization gradient (not learned)
    decision_noise     = 0.01,         # Δ
    sim_periodic       = False,        # similarity space distance: plain Euclidean
    # ── learning ──────────────────────────────────────────────────────
    n_updates          = 100_000,
    learning_rate      = 1e-4,
    adam_betas         = (0.9, 0.999),
    adam_eps           = 1e-8,
    weight_reg         = 0.0,
    activity_reg       = 0.01,
    # ── evaluation ────────────────────────────────────────────────────
    grid_points_per_dim = 40,          # uniform latent grid used to draw the spaces
)
SNAPSHOT_EVERY = 500                   # W, b are stored every this many updates (and before the first one)
INIT_SCALES = [0.03, 0.1, 0.3, 1.0, 3.0]   # sigma0 of Figure 3: W ~ sigma0 N(0, 1), b ~ sigma0 N(0.5, 1)

SHEET_RUN  = os.path.join(HERE, 'sheet_2d_run.pkl')
SCALES_RUN = os.path.join(HERE, 'sheet_2d_init_scales_run.pkl')
COSYNE_SHEET = os.path.join(ROOT, 'plots_and_presentations', 'PDP_meeting', 'presentation_figures',
                            'feature_tunned_dimensions_results.pkl')
SNAP_ITERS = np.arange(0, CFG['n_updates'] + 1, SNAPSHOT_EVERY)   # updates done at each snapshot (0 = initial encoder)


# ── construction (same seeding as the Cosyne run) ─────────────────────────────────────────────────────────────
def build():
    """Dataset, agent options and agent, exactly as in the Cosyne run.

    Leaves numpy's random stream where the original training loop started, so training right after this
    reproduces the Cosyne run."""
    S = CFG['seed']
    np.random.seed(S)
    default_agent_options.seed = S
    default_data_options.seed = S

    data_opts = copy.deepcopy(default_data_options)
    data_opts.relevant_features    = CFG['n_latent_dim']
    data_opts.n_latent_dim         = CFG['n_latent_dim']
    data_opts.extra_features       = CFG['extra_features']
    data_opts.pairs_of_feature_cov = np.array([CFG['latent_corr']])
    data_opts.use_hypersphere      = False
    data_opts.obs_dim              = CFG['obs_dim']
    data_opts.batch_size           = CFG['batch_size']
    data_opts.objects_per_trial    = CFG['items_per_trial']
    data_opts.decoder_weights = CFG['decoder_w_std'] * np.random.normal(size=(data_opts.obs_dim, data_opts.n_latent_dim))
    data_opts.decoder_bias    = np.random.normal(loc=CFG['decoder_b_mean'], size=(data_opts.obs_dim,))
    # flat sheet: Euclidean labels (the latent range keyword is named torus_period by the class)
    dataset = UniformNDDataset(data_opts, torus_period=CFG['latent_period'])

    agent_opts = copy.deepcopy(default_agent_options)   # encoder W, b drawn at import with seed 0
    assert agent_opts.encoder_weights.shape == (CFG['sim_dim'], CFG['obs_dim'])
    agent_opts.n_objects_per_trial = CFG['items_per_trial']
    agent_opts.initial_beta      = CFG['beta']
    agent_opts.decision_noise    = CFG['decision_noise']
    agent_opts.W_b_learning_rate = CFG['learning_rate']
    agent_opts.weight_reg        = CFG['weight_reg']
    agent_opts.activity_reg      = CFG['activity_reg']
    agent_opts.use_adam_update   = True

    agent = millers_law.SimSpaceAgent(agent_opts)       # NB: reseeds numpy with `seed`
    _ = dataset.sample_batch()                          # same draw as the original notebook, keeps the stream aligned
    return dataset, agent_opts, agent


# ── training ───────────────────────────────────────────────────────────────────────────────────────────────────
def train_from_scale(sigma0):
    """Train from the Cosyne draw of W, b multiplied by sigma0 / CFG['weight_scale'].

    The factor is exactly 1.0 for sigma0 = CFG['weight_scale'], so that run is the Cosyne run. Building the agent
    reseeds numpy, so every sigma0 sees the same training batches."""
    dataset, agent_opts, _ = build()
    opts = copy.deepcopy(agent_opts)
    factor = sigma0 / CFG['weight_scale']
    opts.encoder_weights = np.array(agent_opts.encoder_weights) * factor
    opts.encoder_bias    = np.array(agent_opts.encoder_bias) * factor
    agent = millers_law.SimSpaceAgent(opts)             # reseeds numpy with `seed`
    _ = dataset.sample_batch()
    W_hist, b_hist, all_nll = [np.array(agent.W)], [np.array(agent.b)], np.empty(CFG['n_updates'])
    for i in tqdm(range(CFG['n_updates']), desc=f'sigma0 = {sigma0:g}'):
        obs_probe, obs_stim, _, _, closest = dataset.sample_batch()
        _, nll, *_ = agent.update(obs_probe, obs_stim, closest)
        all_nll[i] = float(nll)
        if (i + 1) % SNAPSHOT_EVERY == 0:
            W_hist.append(np.array(agent.W))
            b_hist.append(np.array(agent.b))
    return dict(W_hist=np.stack(W_hist), b_hist=np.stack(b_hist), all_nll=all_nll)


# ── results on disk ────────────────────────────────────────────────────────────────────────────────────────────
def _up_to_date(res):
    cfg = {k: v for k, v in res['cfg'].items() if k != 'periodic_latent'}   # older results carry a (False) flag since removed
    return (cfg == CFG and not res['cfg'].get('periodic_latent', False)
            and np.array_equal(res.get('snap_iters', []), SNAP_ITERS))


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_sheet_run():
    """Results of the sheet run: cfg, W, b, all_nll, W_hist, b_hist, snap_iters."""
    res = _load(SHEET_RUN)
    if res is None or not _up_to_date(res):
        raise RuntimeError(f'{os.path.basename(SHEET_RUN)} is missing or out of date: run `python train_sim_space.py --only sheet`')
    return res


def load_scale_runs():
    """Results of the initial-scale runs: {sigma0: dict(W_hist, b_hist, all_nll)} for every sigma0 in INIT_SCALES."""
    res = _load(SCALES_RUN)
    if res is None or not _up_to_date(res) or any(s not in res['runs'] for s in INIT_SCALES):
        raise RuntimeError(f'{os.path.basename(SCALES_RUN)} is missing or out of date: run `python train_sim_space.py --only scales`')
    return {s: res['runs'][s] for s in INIT_SCALES}


def run_sheet(retrain=False):
    res = _load(SHEET_RUN)
    if res is not None and _up_to_date(res) and not retrain:
        print(f'{os.path.basename(SHEET_RUN)}: up to date')
    else:
        r = train_from_scale(CFG['weight_scale'])
        res = dict(cfg=CFG, snap_iters=SNAP_ITERS, W=r['W_hist'][-1], b=r['b_hist'][-1], **r)
        with open(SHEET_RUN, 'wb') as f:
            pickle.dump(res, f)
        print('saved', SHEET_RUN)
    ref = _load(COSYNE_SHEET)
    if ref is not None:   # the sheet run must be the Cosyne run
        print('  max |NLL - Cosyne NLL| :', np.max(np.abs(res['all_nll'] - np.asarray(ref['all_nll'], dtype=float))))
        print('  max |W - Cosyne W|     :', np.max(np.abs(np.array(res['W']) - np.asarray(ref['all_Ws'][-1]))))
    nll = res['all_nll']
    print(f'  mean log-likelihood: first 1k iters = {-nll[:1000].mean():.3f},  last 1k iters = {-nll[-1000:].mean():.3f}')


def run_scales(retrain=False):
    res = _load(SCALES_RUN)
    runs = res['runs'] if (res is not None and _up_to_date(res) and not retrain) else {}
    missing = [s for s in INIT_SCALES if s not in runs]
    if not missing:
        print(f'{os.path.basename(SCALES_RUN)}: up to date')
    for s in missing:
        runs[s] = train_from_scale(s)
        with open(SCALES_RUN, 'wb') as f:           # saved after every run, so an interrupted job keeps its progress
            pickle.dump(dict(cfg=CFG, snap_iters=SNAP_ITERS, runs=runs), f)
    if missing:
        print('saved', SCALES_RUN)
    for s in INIT_SCALES:
        nll = runs[s]['all_nll']
        print(f'  sigma0 = {s:<5g} mean log-likelihood: first 1k = {-nll[:1000].mean():.3f},  last 1k = {-nll[-1000:].mean():.3f}')


RUNS = {'sheet': run_sheet, 'scales': run_scales}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', choices=list(RUNS), nargs='+', default=list(RUNS), help='which runs to make (default: all)')
    parser.add_argument('--retrain', action='store_true', help='retrain even if an up-to-date result exists')
    args = parser.parse_args()
    for name in args.only:
        RUNS[name](retrain=args.retrain)
