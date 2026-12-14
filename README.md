# Complementary Learning Systems under Miller's Law

This repository models a **stimulus-matching task** with an agent whose generalization
gradient is $e^{-\beta d(s_i, s_j)}$. A probe is shown with a set of stored stimuli, and the
agent picks one through a softmax over similarities that includes a decision noise $\Delta$:

$$P(j^\ast \mid \text{probe}) = \frac{e^{-\beta d_{j^\ast}} + \Delta}{\sum_j e^{-\beta d_j} + N\Delta}$$

* **Identification**: the probe is one of the stored items.
* **Generalization**: the probe is a new item, and the correct answer is the closest stored item.

$\beta$ sets the **compression**: a small $\beta$ gives broad, compressed representations, and a
large $\beta$ gives sharp, item-specific ones. The notebooks ask how this
identification–generalization trade-off arises. They also ask how $\beta$ and the similarity space
itself can be *learned*, and how both depend on the statistics of the items.

Each section below covers one notebook: why it was run, what it does, its main plot (taken from the
notebook's own saved outputs, in `readme_figures/`) and what it shows.

---

## Contents

1. [Original theory](#1-original-theory)
2. [Noise models](#2-noise-models)
3. [Learning the compression β](#3-learning-the-compression-β)
4. [Compositionality: combining features](#4-compositionality-combining-features)
5. [Multi-item processing: binding errors](#5-multi-item-processing-binding-errors)
6. [Learning a similarity space from high-dimensional observations](#6-learning-a-similarity-space-from-high-dimensional-observations)
7. [Statistical learning](#7-statistical-learning)
8. [PDP meeting experiments](#8-pdp-meeting-experiments-plots_and_presentationspdp_meeting)
9. [Cosyne 2027 figure](#9-cosyne-2027-figure)
10. [Empty or placeholder notebooks](#10-empty-or-placeholder-notebooks)

---

## 1. Original theory

### `notebooks/original_theory/first_test.ipynb`

**Reason.** To reproduce the basic theory: compression creates a trade-off between
identification and generalization, and that trade-off produces a set-size effect.

**Idea.** There are 5 stimuli, uniform on [0, 1], with absolute distance. The notebook sweeps
$\beta$ at several noise levels and computes the mean identification and generalization
probability. It then finds the best $\beta$ for each set size (1 to 50 items).

![original theory](readme_figures/original_theory_first_test.png)

**Conclusion.** Identification rises steadily with $\beta$. Generalization has an
**interior optimum** (β ≈ 14 for Δ = 0.1). Noise lowers both curves. At the optimal β, both
probabilities fall quickly as the number of items grows, which is a Miller-like capacity limit.

---

## 2. Noise models

### `notebooks/noise_stress_test/noise_test.ipynb`

**Reason.** The trade-off depends on the decision noise Δ. This notebook tests whether other
ways of adding noise also produce it.

**Idea.** The setting is a 1D ring (a periodic latent space) with a fixed similarity-space agent.
It compares four noise models:
1. Δ in both the numerator and the denominator (the standard model).
2. Perceptual noise σ added to the stimuli, with Δ = 0.
3. Δ in the numerator only.
4. A uniform mixture $(1-\delta)\,p + \delta/N$.

![noise test](readme_figures/noise_test.png)

**Conclusion.** Only the standard model (shown above) gives a generalization curve that **peaks
and then falls**.
* Perceptual noise σ and the uniform mixture make generalization **increase monotonically**
  with β, so there is no trade-off.
* Numerator-only Δ is not a valid probability: it goes above 1 and blows up at large β.

The trade-off therefore comes from the specific way Δ enters both the numerator and the
denominator.

---

## 3. Learning the compression β

### `notebooks/learning_compression/learning_compression.ipynb`

**Reason.** To test whether gradient descent on the generalization negative log-likelihood (NLL)
finds the optimal $\beta$. The notebook also asks what happens when β depends on the stimulus
and the task statistics are not uniform.

**Idea.**
* First, a single β is learned on a periodic 1D "color" space. It converges to the β that
  maximizes generalization.
* Then a stimulus-dependent β(s) (100 bins) is learned under several conditions:
  * uniform data;
  * probes concentrated in [0.6, 0.8] (a "sharp probe range");
  * stored items concentrated in [0.6, 0.8] (a "sharp stimulus range");
  * a mix of two tasks, a fine task within the "blue" range and a global task;
  * a finite set of 8 colors.
* The notebook also looks at the shape of the β gradient as a function of the distances to the
  nearest and second-nearest items.

![learning compression](readme_figures/learning_compression.png)
*Shown: the two-task condition. β is learned for each stimulus value; half the trials are a fine
discrimination task within the 0.6–0.8 range.*

**Conclusion.**
* Learned β converges to the analytical optimum.
* β(s) adapts to the task statistics:
  * Where a fine discrimination task is concentrated, β **rises a lot** (sharper representations,
    less compression). Everywhere else it stays at the baseline optimum.
  * If only the probes are concentrated, β **falls** inside the probe range (broad generalization
    there) and rises elsewhere.
  * With a finite set of 8 colors, β forms **peaks at each category center**.
* The β gradient is non-monotonic in the distance to the nearest item. Its zero crossing is close
  to $1/\sqrt{\beta}$.

### `notebooks/learning_compression/looking_for_my_hat.ipynb`

**Reason.** To look closely at the "finite category of colors" case. For example, when you look
for one specific known hat, how sharply tuned should you be?

**Idea.** The distance is $\sin^2(\pi d)$, there are 8 fixed probe colors, and the stored items
are uniform. β(s) is learned over 5M iterations. The notebook then plots the similarity profile
around one category.

![looking for my hat](readme_figures/looking_for_my_hat.png)

**Conclusion.** β(s) develops **sharp peaks at the category colors**, with lower β between them.
The similarity around a category is narrow and almost box-like, with small side lobes. A finite
set of categories produces category-specific sharpening.

### `notebooks/learning_compression/parameterizing_beta.ipynb`

**Reason.** Per-bin β updates are noisy and local. This notebook tests whether a smooth
**polynomial parameterization** of β(s) gives cleaner solutions.

**Idea.** The same experiments as `learning_compression` (single β, uniform data, sharp probe
range, and others), but β(s) is a polynomial with 30 coefficients. A soft barrier keeps β
positive.

![parameterizing beta](readme_figures/parameterizing_beta.png)
*Shown: the sharp-probe-range condition (probes in [0.6, 0.8]).*

**Conclusion.** The polynomial gives the same qualitative result: β falls in the probe range and
rises outside it. However, the polynomial is not periodic, so it **blows up at the boundary**
(s → 1). Only the first experiments were run with this parameterization. The later cells are
copies of the per-bin versions.

### `notebooks/learning_compression/smooth_beta_update.ipynb`

**Reason.** This tests the alternative suggested in the notebook's header: keep per-bin β, but
**smooth the gradient** with a Gaussian kernel instead of parameterizing β.

**Idea.** The β(s) gradient is convolved with a Gaussian kernel before each update. The distance
is non-periodic $|s_i - s_j|$. This is run on uniform data.

![smooth beta update](readme_figures/smooth_beta_update.png)

**Conclusion.** On uniform data, the smoothed β(s) converges to a roughly flat profile near the
optimal β, with mild bumps at the edges (from the non-periodic boundary). Only the uniform case
was run. The sections after it (sharp ranges, two tasks, categories) have no outputs.

### `notebooks/delta_and_KDE/delta_and-KDE.ipynb`

**Reason.** To compare the Δ-noise choice model with a **kernel density estimate (KDE)** model.
The question is whether a KDE-style inverse temperature also has an optimal compression.

**Idea.** The notebook first reproduces the trade-off and the information curves for the Δ model
and learns β by gradient descent. It then sweeps and learns the inverse temperature of a KDE
likelihood on the same data.

![delta and KDE](readme_figures/delta_and_KDE.png)

**Conclusion.** In the Δ model, learned β converges to the optimum (β ≈ 11.5). In the KDE
model, the inverse temperature **goes to ~0**: maximum compression, with no interior optimum. The
trade-off comes from the choice-with-noise model, not from density estimation.

---

## 4. Compositionality: combining features

### `notebooks/compositionality/prob_dist_operators.ipynb`

**Reason.** Before building multi-feature agents, this notebook works out how combining
probabilities (AND / OR) relates to combining distances (Minkowski metrics with different r).

**Idea.** It draws contour plots of:
* the AND ($P_hP_f$) and OR ($P_h+P_f-P_hP_f$) probability rules;
* the Minkowski distance for r = 1 and for r < 0;
* the probabilities those distances induce, and the distances those probabilities induce.

![prob dist operators](readme_figures/prob_dist_operators.png)

**Conclusion.**
* An r = 1 (city-block) distance induces an **AND** over the per-feature similarities.
* r → −∞ (the minimum distance) induces an **OR**-like rule.
* The Minkowski order r therefore sets how conjunctive or disjunctive feature combination is.

### `notebooks/compositionality/testing_composition_similarities.ipynb`

**Reason.** To check whether two single-feature agents, each with its own β and Δ, can be
**composed** into one agent that does better than either alone.

**Idea.**
* Two periodic 1D features, each with its own agent (β = 15, Δ = 0.1 and β = 13, Δ = 0.18).
* They are combined into a `ComposedAgent1D` (an OR rule).
* Agent 1's β is swept while agent 2 is held fixed.
* The composed agent is scored two ways: each agent picks its own closest item, or one label is
  taken from the composed space.

![composition](readme_figures/testing_composition_similarities.png)

**Conclusion.** The composed agent does **much better** than either feature alone
(generalization ≈ 0.63 versus 0.42 and 0.37). It keeps the interior optimum in agent 1's β, and
that optimum sits close to the single-feature optimum.

### `notebooks/compositionality/minkowski_agent.ipynb`

**Reason.** To combine two torus features through a Minkowski distance and compare two ways of
adding noise.

**Idea.** On a 2D torus, with r = 2:
* **Standard:** Minkowski on the raw distances, then the Δ-softmax.
* **Log:** each feature is first turned into a "log distance", $-\log(e^{-\beta d}+\Delta)$, and
  these are then combined with Minkowski.

The notebook also plots contours of the log-Minkowski combination for r = −∞, −2, 1 and +∞
(MIN, OR, AND, MAX).

![minkowski agent](readme_figures/minkowski_agent.png)

**Conclusion.** Both models keep the trade-off. The log version (dashed) has **broader
generalization peaks with higher tails** at large β. For low noise, though, its identification
plateaus lower. The contour plots show that the log-Minkowski family moves smoothly between MIN-,
OR-, AND- and MAX-like combinations as r goes from −∞ to +∞.

### `notebooks/compositionality/infering_minkowski_order.ipynb`

**Reason.** To test whether the Minkowski order r used to *generate* the labels can be recovered
by finding the agent r that maximizes generalization.

**Idea.** The notebook builds 2D torus datasets whose closest-item labels use different r
(−3, −1, 0.1, 1, 3). For each one, it sweeps the agent's r over [−5, 5] and finds the best r for
each sample.

![infer minkowski order](readme_figures/infering_minkowski_order.png)

**Conclusion.** **It does not work.** Whatever the true r, the best agent r clusters around
**≈ 0.5–0.7**, with outliers stuck at the sweep limits (±5). Generalization probability does not
identify the data's Minkowski order. A commit message in the history records the same result
("infering minkowski order from data not working?").

---

## 5. Multi-item processing: binding errors

### `notebooks/multi_item_processing/binding_errors.ipynb`

**Reason.** To extend the theory to remembering **two items at once** and to predict **binding
(swap) errors**.

**Idea.**
* The two-item likelihood uses the summed distance $d(s_1,\hat s_1)+d(s_2,\hat s_2)$.
* The binding-error probability is $\ell_{21}/(\ell_{12}+\ell_{21})$, plotted against the
  distance between the items for several β and Δ.
* Pair identification and generalization are compared with single-item performance.
* Swap probability is computed against β.
* A binding-constrained encoder (eq. 136, $\delta_{\rm eff}=\delta_2+\theta_\pi[-\log\pi]$) is
  tested with several $\theta_\pi$.

![binding errors](readme_figures/binding_errors.png)

**Conclusion.**
* Binding errors fall as the items get further apart and as β grows. Noise sets a floor on the
  swap rate.
* For two items, **identification saturates at a lower β**, while **the generalization optimum
  moves to a much lower β and drops steeply**. Remembering more items requires stronger
  compression.
* A larger $\theta_\pi$ cuts identification swaps at moderate β but leaves generalization swaps
  almost unchanged.

---

## 6. Learning a similarity space from high-dimensional observations

In these notebooks, latent features are passed through a random decoder into an observation space
(for example 20-D). The agent has to learn an encoder (W, b) into a low-dimensional similarity
space, and sometimes β as well.

### `notebooks/multi_tim_stim/recovering_original_results.ipynb`

**Reason.** A sanity check: with a 1D latent, a 1D observation and an identity encoder, the
`StimulusMatchingAgent` should reproduce the original theory.

**Idea.** A β sweep at several noise levels, using the agent and dataset classes in `clsm`.

![recovering original results](readme_figures/recovering_original_results.png)

**Conclusion.** It reproduces the original trade-off (monotonic identification, peaked
generalization), so the class-based pipeline matches the analytical model.

### `notebooks/multi_tim_stim/dataset_generator_plots.ipynb`

**Reason.** To inspect the `LatentFeatureDataset` generator used to build compositional versus
conjunctive datasets.

**Idea.** The notebook plots:
* the latent probes and stimuli;
* the smooth-noise map that creates "extra features";
* outlier clusters;
* how the feature correlation ρ changes the shape of the latent distribution, in 2D and 3D.

![dataset generator](readme_figures/dataset_generator_plots.png)

**Conclusion.** The generator gives control over dataset structure. ρ = 0 gives independent
(compositional) features, and ρ → 1 collapses the latent onto a line (conjunctive). Extra
features are smooth nonlinear functions of the relevant ones.

### `notebooks/multi_tim_stim/conjunctive_vs_compositional.ipynb`

**Reason.** To test whether learning an encoder (and β) from 20-D observations of a correlated
(ρ = 0.6) 2D latent recovers the trade-off.

**Idea.**
* The `StimulusMatchingAgent` learns W, b and a β map by NLL descent.
* The notebook compares id/gen curves before and after learning.
* It plots generalization and identification across regions of the latent space.
* It plots the β gradients and the similarity-space "flow" produced by replaying a given point
  as a probe or as a stimulus.

![conjunctive vs compositional](readme_figures/conjunctive_vs_compositional.png)

**Conclusion.** **Before learning**, generalization falls monotonically with β (no interior
optimum), because the random encoder scrambles the geometry. **After learning**, the classic
trade-off comes back with a clear optimum (β ≈ 20). The learned space keeps the latent ordering.
Compression varies only slightly across space (1/β ≈ 0.0665–0.0671), with more compression in the
dense center.

### `notebooks/multi_tim_stim/sim_space_through_learning.ipynb`

**Reason.** To follow *how* the similarity space reorganizes during learning, and what each
replayed item does to it.

**Idea.** Agent snapshots are taken at iterations 0, 100, 1000 and 19 500. For each snapshot,
every point on a uniform grid is replayed as a probe or as a stimulus. The notebook measures the
resulting Δβ, the encoder update (a vector field), and ΔNLL.

![sim space through learning](readme_figures/sim_space_through_learning.png)

**Conclusion.**
* Early on, the space is folded, and replays push it apart ("disentangling") with large updates.
* Later, the space is a smooth sheet. Replaying **central** items lowers the NLL and raises β,
  while replaying **peripheral** items increases compression.
* The update magnitudes shrink by about an order of magnitude as learning settles.

### `notebooks/multi_tim_stim/learning_sim_space_toroid.ipynb`

**Reason.** To test whether a non-periodic 2D similarity space can be learned for a **toroidal**
latent space.

**Idea.** A 2D torus is decoded into 20-D, and the `SimSpaceAgent` learns the encoder with β
fixed at 20 (Adam, weight regularization). The notebook compares id/gen curves and the geometry
before and after learning.

![toroid](readme_figures/learning_sim_space_toroid.png)

**Conclusion.**
* Learning turns the folded initial embedding into a **flat sheet** in which both angles vary
  smoothly. However, the angles come out mixed and rotated (Pearson |r| 0.84–0.92 with mixing).
* The periodic seam is **not** wrapped: the hue jumps from one edge to the other.
* The generalization peak rises after learning (≈ 0.37 → 0.46 at Δ = 0.01).

### `notebooks/results_torus/torus_dataset.ipynb`

**Reason.** To check that `TorusDataset` samples correctly and computes closest-item labels with
the periodic (toroidal) distance.

**Idea.** The notebook samples (θ₁, θ₂) on [0, 2π)², embeds them as a 3D donut, compares
Euclidean and toroidal distance from a point near the seam, and shows example trials with the
closest item marked.

![torus dataset](readme_figures/torus_dataset.png)

**Conclusion.** Sampling is uniform over the flat torus. Toroidal distance correctly treats
points across the 0/2π seam as close, so the labels respect periodicity.

### `notebooks/plot_results.ipynb`

**Reason.** To plot the saved results of the CogSci runs (`scripts/cogsci/*.pkl`): 2D-to-2D
datasets with no, some or full feature correlation, and a circular dataset.

**Idea.** For each experiment it plots id/gen curves before and after learning, NLL and gradient
traces, and the learned similarity space with compression (1/β) maps.

![plot results](readme_figures/plot_results.png)
*Shown: one experiment's before/after id/gen curves.*

**Conclusion.** In every dataset the same pattern appears. Before learning, generalization has
no interior optimum. After learning the encoder and β, the trade-off comes back with a clear peak
(around β ≈ 20 in the experiment shown). The NLL drops within the first ~1k iterations.

---

## 7. Statistical learning

### `notebooks/statistical_learning/first_test.ipynb`

**Reason.** To move from item matching to a **class-inference (statistical learning)** setting:
does the compression trade-off, and its dependence on set size, still hold?

**Idea.**
* N training points in [0, 1]² are labelled by a Voronoi partition into C = 5 classes (an
  alternative dataset uses Gaussian clusters).
* A `CompetitivePosteriorAgent` classifies m query points. Its kernel is
  $e^{-\beta d}+\delta$, with competitive responsibilities.
* The notebook sweeps β and δ, then sweeps training-set size N and number of query items m. It
  records the best β and plots generalization against how close the query points are to each
  other.

![statistical learning](readme_figures/statistical_learning.png)

**Conclusion.**
* With δ = 0, generalization rises **monotonically** with β. **With δ > 0, an interior optimum
  appears** (the same role Δ plays in the item model).
* Performance increases with training size N. It falls slowly with the number of query items m
  when N is small.
* The **optimal β falls as m grows** (more compression when more items are processed together)
  and **rises with N** (denser training data allows sharper kernels).

---

## 8. PDP meeting experiments (`plots_and_presentations/PDP_meeting/`)

These notebooks use the encoder-learning `SimSpaceAgent` / `PeriodicSimSpaceAgent` on structured
latent geometries, and were prepared for the PDP meeting.

### `presentation_plots.ipynb`

**Reason.** Builds the 1D explanatory figures for the talk, and collects the results of the other
PDP notebooks into presentation figures and GIFs.

**Idea.** It draws similarity gradients for small and large β, and the id/gen trade-off. It also
renders the evolution GIFs (ring, torus, helix, feature-tuned dimensions), the before/after id/gen
panels, the item-frequency panels, the activity-regularization comparison and the buffer-sweep
figures, all saved in `presentation_figures/`.

![presentation plots](readme_figures/pdp_presentation_plots.png)

**Conclusion.** This is the canonical presentation version of the trade-off: identification
saturates with β, generalization peaks, and noise lowers both.

### `baseline_learning.ipynb`

**Reason.** The baseline for encoder learning: a 2D torus decoded into a high-dimensional space,
with a 2D (non-periodic) similarity space learned with Adam.

![baseline learning](readme_figures/pdp_baseline_learning.png)

**Conclusion.** Learning unfolds the random embedding into a clean sheet with **axis-aligned**
dimensions (Pearson r ≈ 0.998 between each similarity dimension and one torus angle). The
generalization peak rises after learning. The seam still cannot wrap in a flat space.

### `feature_tunned_dimensions.ipynb`

**Reason.** To find out what makes the learned dimensions line up with the latent features
("feature-tuned" dimensions).

**Idea.** On a uniform 2D latent, the same agent is trained with and without **activity
regularization** (on the norm of the similarity-space activity).

![feature tuned](readme_figures/pdp_feature_tunned_dimensions.png)
*Shown: with activity regularization.*

**Conclusion.** With activity regularization, the learned space is a square sheet whose axes
**match the latent features**. Without it, the sheet is bent and rotated, and the features are
mixed. Activity regularization is what makes the dimensions feature-tuned.

### `recovering_ring.ipynb`

**Reason.** To test whether a **1D periodic latent** (a "color ring") can be recovered as a
closed loop in a 2D similarity space.

**Idea.** 1D torus → 20-D observations → 2D `SimSpaceAgent`, trained for 200k iterations with
weight and activity regularization. The notebook includes unit checks of the periodic labels and
plots generalization probability against latent position.

![ring](readme_figures/pdp_recovering_ring.png)

**Conclusion.** The encoder bends the initially open curve into a **closed ring** that keeps the
hue order, so the periodicity is recovered. Generalization across the latent becomes more even,
and the seam penalty seen before learning is reduced.

### `recovering_torus.ipynb`

**Reason.** The same test for a **2D torus** embedded in a 3D similarity space.

**Idea.** 2D torus → 50-D observations → 3D `SimSpaceAgent`, with 90% seam-crossing trials
oversampled.

![torus](readme_figures/pdp_recovering_torus.png)

**Conclusion.** The learned 3D space forms a **closed, donut-like** surface in which both angles
wrap. Torus topology can be recovered from matching-task feedback alone.

### `recovering_helix.ipynb`

**Reason.** To test pitch-like structure: a **Shepard helix**, where notes an octave apart share
chroma.

**Idea.** Notes span 4 octaves (chroma weight 1, height weight 1/12), with octave-crossing
trials oversampled. The agent learns a 3D similarity space.

![helix](readme_figures/pdp_recovering_helix.png)

**Conclusion.** The initial 1D curve coils into a **helix-like spiral**, so notes an octave
apart come closer together while height is kept. Chroma circularity is partly recovered.

### `seam_priority.ipynb`

**Reason.** To find out how much of the training data needs to cross the seam (or the octave)
for the periodic structure to be learned.

**Idea.** The seam (or octave) oversampling fraction is swept from 0 to 1 for the ring, the 2D
torus and the helix, with 5000 training steps. Generalization is measured on seam-only (or
octave-only) trials.

![seam priority](readme_figures/pdp_seam_priority.png)

**Conclusion.**
* **Ring:** seam performance improves as oversampling increases and levels off around 0.2–0.6
  (≈ 0.34 → 0.49; chance is 0.2).
* **Helix:** octave oversampling *hurts* slightly. Performance is best at 0 and falls to ≈ 0.29
  at 1.0.
* **Torus:** see `prioritized_samples` below.

### `prioritized_samples.ipynb`

**Reason.** The same question as `seam_priority`, run longer (50k iterations for the ring, 20k for
the torus) with learning curves.

![prioritized samples](readme_figures/pdp_prioritized_samples.png)

**Conclusion.** The effects are **small**. For the ring, seam performance rises from ≈ 0.389
to ≈ 0.404 and levels off around a proportion of 0.4. For the torus it peaks at a proportion of
0.7 (≈ 0.369) and drops when every trial is a seam trial (≈ 0.360). With enough training, seam
oversampling helps only slightly.

### `item_frequency.ipynb`

**Reason.** To see how **non-uniform item frequency** changes the learned similarity space, and
whether it matters if the dense region is in the probes or in the stored stimuli.

**Idea.** The agent is pre-trained on uniform data (100k iterations). It is then trained for 50k
iterations with 90% of samples in a dense region, applied either to probes or to stimuli. This
is run in three settings: a 1D ring with a periodic agent, a 2D torus with a periodic agent, and
a 1D ring with a 2D agent.

![item frequency](readme_figures/pdp_item_frequency.png)

**Conclusion.**
* When the dense region is in the **stimuli**, the encoder **expands** that region: it gets a
  steeper slope and higher resolution.
* When the dense region is in the **probes**, the effect is weak and mostly the opposite: the
  region is slightly compressed.

The similarity space allocates resolution to where stored items are dense.

### `item_distribution.ipynb`

**Reason.** An earlier version of the item-frequency experiment on the ring.

**Idea.** A ring is first learned with uniform data. Training then continues with a probe
distribution concentrated in [3π/4, 5π/4]. The notebook compares the resulting rings and the
local resolution along the ring.

![item distribution](readme_figures/pdp_item_distribution.png)

**Conclusion.** The ring keeps its shape and order after training with the bump, but the
overall scale shrinks. The local-resolution plot is noisy and shows no clear expansion inside the
bump. This fits the weak probe-density effect found in `item_frequency`.

### `replay_buffer.ipynb`

**Reason.** To study learning when the agent only sees items from a **small stored buffer** (a
hippocampal-replay-like setting) instead of fresh samples.

**Idea.** A uniform 2D latent with a buffer of 20 items. The agent is trained for 500k iterations
with a high learning rate. The notebook plots the buffer items and the whole latent grid in
similarity space.

![replay buffer](readme_figures/pdp_replay_buffer.png)

**Conclusion.** With few buffer items, the learned map only needs to separate *those* items. The
rest of the space is **distorted and collapsed**, with points pushed onto edges and folds, and
several buffer items end up overlapping. A small buffer does not support a faithful global
geometry.

### `buffer_size_sweep.ipynb`

**Reason.** To measure how much stored data is needed to recover the latent geometry.

**Idea.** For a 2D torus with a periodic agent, buffer sizes from 5 to 400 are tested (5 seeds,
10k iterations), with buffers made of random samples or of a regular grid. Three metrics are
recorded: mean pairwise distance (spread), participation ratio (dimensions used) and the linear
R² of the latent recovery.

![buffer size sweep](readme_figures/pdp_buffer_size_sweep.png)

**Conclusion.** Small buffers (≈ 5) give a **collapsed, ~1D** space. The participation ratio
reaches 2 (full dimensionality) from about 100–200 random items, while R² levels off around 0.66.
A **grid** buffer reaches PR = 2 with far fewer items (≈ 10). How the buffer covers the space
matters more than how many items it holds.

---

## 9. Cosyne 2027 figure

### `plots_and_presentations/cosyne_2027/cosyne_2027_plots.ipynb`

**Reason.** Combines the main PDP results into a single multi-panel abstract figure
(`cosyne_figure.pdf`).

**Idea.** The panels show:
* (b) similarity spaces before and after learning for the color ring, pitch helix, 2D sheet and
  torus;
* (c) the id/gen trade-off before and after learning for each geometry;
* (d) the effect of oversampling probes versus stimuli;
* (e) the effect of activity regularization;
* (f) participation ratio and R² against buffer size, for random and grid buffers.

![cosyne](readme_figures/cosyne_2027_figure.png)

**Conclusion.** The figure states the overall claim: a stimulus-matching objective with noisy
choice
1. produces an identification–generalization trade-off that **becomes sharper after learning**;
2. recovers the latent topology (ring, helix, sheet, torus);
3. allocates resolution to where stored items are frequent;
4. produces feature-aligned dimensions under activity regularization;
5. needs a buffer that covers the space well.

---

## 10. Empty or placeholder notebooks

* `notebooks/multi_dim_stim.ipynb` only defines JAX helper functions (periodic $\sin^2$ distance,
  stimulus-dependent β). It was never run and has no results.
* `plots_and_presentations/PDP_meeting/1d_examples.ipynb` is empty.
