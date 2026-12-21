# Condition-level response estimation for stglm

**Status:** Step 1 implemented on the `condition-glm` branch as plain NumPy and MATLAB functions. Not yet merged.

## Decision

Implement a conventional condition-level GLM as an independent feature first.
Write it as matching NumPy and MATLAB functions, not in the Rust core. The fit
is one factorization and a few matrix products, which both languages already
hand to optimized libraries. A Rust version was built first and was about four
to six times slower than NumPy on a 10,800 frame, 330 column, 5,000 voxel
problem. The work is mainly conventions, diagnostics and tests.

Then use the GLM to investigate real fUS datasets. Measure how much response
shape varies across regions, sessions and conditions. Defer automatic HRF
learning and selection until that investigation is done. The deferred work
section lists the measurements that will decide what to build next.

This order does not postpone the science. Measuring shape variation requires
flexible per-condition curves, and this fit produces them. There is no
separate prototype stage, because the investigation of real data serves that
purpose.

The fit answers two questions. What does the average event-related response
look like in each region or condition? Which features of that response
reproduce across runs?

An event-locked curve includes the effects of stimulus duration and neural
dynamics. Interpreting it as a vascular impulse response requires assumptions
about the input. Each analysis should state whether it models impulses or
duration-weighted events. Using an estimated response in a later single-trial
analysis stays an explicit choice by the caller.

## Scientific rationale

Today, callers supply nuisance regressors X, trial basis blocks C, labels and
time series Y. The [LSS model](tutorial_introduction.md) isolates each trial
in turn. Averaging those estimates generally differs from fitting one shared
response per condition.

For each observed condition g, sum its trial blocks, S_g = sum(C_i for i in g).
Fit all conditions and nuisance terms jointly by least squares.

    A = [X S_0 ... S_(K-1)]
    Y = X gamma + sum_g S_g alpha_g + error

This joint fit is the base model that class-aware LSS already factorizes. The
existing fit computes alpha_g internally as an intermediate step (`u_proj` in
[apply.rs](../crates/stglm-core/src/apply.rs)). The new fit returns it
directly and does not need trial blocks. Each trial's betas are its condition's
alpha_g plus a trial-specific correction, and the tests check this identity in
both languages.

Use one event group for a pooled response. Separate groups allow both shape
and amplitude to vary. Pooling can obscure opposite responses or latency
differences. A common shape with separate condition gains would require an
additional constraint and is outside this fit. The investigation will show
whether that constraint is worth adding.

## fUS example

At an illustrative 10 Hz over a 20 s window, compare the following designs.
Keep every acquired sample in Y for all three.

| Basis | Coefficients per condition | Main trade-off |
| --- | ---: | --- |
| FIR at 0.1 s | 200 | Maximum lag flexibility, potentially noisy |
| FIR at 0.5 s | 40 | Easy to interpret, timing limited by bin edges |
| 10 cubic B-spline functions | 10 | Smooth curve, may miss sharp features |

Build each condition's event train on the run timeline and convolve it with
each basis function. For coarse FIR, each lag bin spans five sample intervals.
For splines, reconstruct the curve as H alpha_g, where H contains the sampled
basis functions. State the spline boundary rule, for example whether the
curve is free or forced to zero at onset.

Onsets rarely fall exactly on a sample. Either round each onset to the nearest
sample and report the largest rounding error, or build the event train on a
finer grid, convolve there and average down to the sampling grid. Use the same
rule for every design being compared.

Plot the curves on the same time axis with individual runs visible. Compare
onset, peak and recovery across runs and regions. Per-run curves come from
either of two approaches:

- Label each event with a combined run and condition group, for example
  `run * K + condition`. One joint fit then gives a curve per run and
  condition with shared nuisance terms.
- Fit each run separately.

The fit does not know about runs. Run-specific intercepts and drift terms
belong in X, and the caller builds them.

Faster sampling also adds design rows. Parameter count alone cannot establish
poor conditioning. Check the actual event timing, repetition count, nuisance
overlap, rank and sensitivity to window length. Regularly spaced events can
make lag columns redundant. Temporal correlation affects uncertainty even
with full rank. Construct each run separately before censoring, keep responses
within run boundaries and apply consistent filtering to design and data.

## Circularity and validation

Estimating a prespecified curve from all runs is a legitimate descriptive
analysis. Selection enters when the observed curve influences the basis,
window, ROI or effect subsequently reported. For example, selecting the lag
with the largest A minus B difference and testing that difference at the
selected lag on the same runs favours noise peaks.

| Intended use | Recommended procedure |
| --- | --- |
| Exploratory plots | Use all runs, show variability and record choices as exploratory. |
| Confirmatory contrast | Prespecify the basis and contrast or freeze choices using independent pilot runs. |
| Trial amplitudes with a learned shape | Learn on other runs, normalize the template consistently and estimate amplitudes on the held-out run. Record fold membership and template scale. |
| Prediction on new runs | Split by run before learning the basis. Tune flexibility within training runs. Freeze the transform for training and test features within each outer fold. |

For example, with runs 1 through 5, reserve run 5 for evaluation. Use only
runs 1 through 4 to select the spline dimension, estimate a pooled template
and define its scale. Apply that template to run 5. Rotate the held-out run
for cross-fitted amplitudes. Overlapping training sets induce dependence
between folds. Cross-fitting alone does not validate ordinary trialwise
standard errors. With a single run, prefer a prespecified basis or keep the
results exploratory. Randomly splitting adjacent trials can share signal
through overlapping responses.

The path from a learned template to trial amplitudes uses the existing fit.
Reconstruct the frozen template h from the condition coefficients and
normalize it. Build each trial block C_i by convolving that trial's events
with h. Then call the existing trial fit with one basis function.

**Decoder labels matter twice.** Pooling events removes condition labels from
the template fit, but the data still influence the result. In addition,
class-aware LSS groups other trials by label. For ordinary prospective decoding,
use a single LSS group or grouping information available at prediction time
for both training and test features. Never use held-out target labels to
construct features. A precomputed set of cross-fitted amplitudes can also
leak information if training features used the decoder's test runs to learn
their templates. Rebuild features inside each outer split.

For permutation inference, respect the experiment's exchangeability constraints
and repeat every label-dependent selection and fit under each relabeling.
The existing prepared permutation handle holds C fixed. It cannot by itself
test a pipeline that learns C from the permuted labels. A pooled template
learned from a single event group does not depend on the labels. Trial blocks
built from it can therefore stay fixed in the prepared handle for a valid
conditional label permutation test. This is the recommended route when
permutation inference is needed.

See [Kriegeskorte et al. on circular selection](https://www.nature.com/articles/nn.2303).
[GLMsingle](https://elifesciences.org/articles/77599) illustrates the alternative
of selecting from a finite HRF library in fMRI. Its library would need
validation for fUS.

## Proposed interface

Accept condition blocks S as the primary input. Callers who build S directly
from event trains never allocate trial blocks, which is where the memory
saving comes from. A small helper sums existing trial blocks by label for
callers who already have C.

| | Python | MATLAB |
| --- | --- | --- |
| Call | `stglm.fit_condition_glm(X, S, Y)` | `[betas, info] = stglm_fit_condition_glm(X, S, Y, B)` |
| S | (K, B, T), always 3-D | (T, B, K), or (T, B) when K is 1 |
| Betas | (V, B, K) | (K, B, V) |
| Nuisance coefficients | (V, P) | (P, V) |
| Residual sum of squares | (V,) | (V, 1) |
| Helper | `stglm.sum_condition_blocks(C, labels)` | `stglm_sum_condition_blocks(C, labels)` |

X and Y keep their current time-first layouts. K follows input block order.

**The number of basis functions is never inferred from the number of
dimensions.** This deliberately differs from the existing C convention, where
a 2-D C means one basis function and many trials. Python requires a 3-D S,
since NumPy keeps singleton dimensions. MATLAB drops trailing singleton
dimensions, so a T x B x 1 array arrives as T x B. The pooled fit with one
condition is the most common case, so MATLAB takes B as a required argument
and checks it against size(S, 2). A T x 1 x K array then means K scalar
conditions, and a T x B array means one condition with B columns.

The helper omits absent labels and returns the sorted IDs of the conditions
it kept. A missing condition should never look like a measured zero. This
matters because the existing fit fills absent classes with zeros internally.

For scale, 10,800 frames, 469 trials and 40 bins require about 1.62 GB for
dense float64 C. Eight condition blocks require about 28 MB for S, excluding
solver scratch space. These are illustrative storage calculations.

### Numerical conditioning and diagnostics

The pivoted QR in the trial fit compares each diagonal entry of R against rank_tol
times the largest diagonal entry, without scaling the columns first. The
result therefore depends on the units of each column. Nuisance columns in
signal units mixed with 0 and 1 FIR columns could trigger a false rank
failure or hide a nearly collinear design.

For the new fit, scale each column of A to unit norm before factorizing.
Apply the rank tolerance to the scaled problem and unscale the coefficients
afterwards. The existing trial fit keeps its current behaviour.

Report the following for each fit:

- Rank and column count.
- The reciprocal condition number of the scaled design, from the singular
  values of R.
- Row count and rows minus rank. Filtering lowers the effective degrees of
  freedom and temporal correlation affects uncertainty, so this is not an
  inferential quantity.

Reject rank-deficient designs with an actionable error that names every column
involved. These are the columns with weight in the null vectors of R.

The residual sum of squares per voxel comes almost for free from the
factorization. It allows in-sample comparison of basis sets, such as FIR
against splines with the same nuisance terms. Out-of-sample comparison still
needs the run-wise procedure described earlier. Returning the nuisance
coefficients lets callers rebuild fitted values and residuals.

## Implementation options

| Option | Benefit | Cost |
| --- | --- | --- |
| NumPy and MATLAB functions in the package (chosen) | Short, fast, no build step, same conventions and diagnostics as the rest of the package | Two implementations to keep matched. Not available to Rust or C callers |
| Return condition coefficients during LSS | Almost free, since the existing fit already computes them | Still requires trial blocks and all LSS work |
| Standalone fit in the Rust core | One implementation for all languages | Bindings in four layers for a simple regression, and slower than NumPy as built |

The main package benefit is consistent shapes, diagnostics and a documented
path to trial fitting. Both functions are held to one shared fixture,
`tests/fixtures/condition_glm.json`, whose answers come from an independent
least-squares solve.

## Delivery and acceptance

1. **Implement the fit (done).** Scale the columns, factor once with QR, and
   return the condition coefficients, nuisance coefficients and residual sum
   of squares. Follow the same steps in NumPy and MATLAB. Do not change current
   fit or permutation outputs.
2. **Validate and document.** Check noiseless recovery with overlapping
   events, drift and correlated noise. Check agreement with independent NumPy
   and MATLAB solutions to 1e-8 absolute tolerance on well-conditioned
   unit-scale fixtures. Test label gaps, singleton conditions, the MATLAB B
   argument, badly scaled columns, chunk sizes, rank failure and run
   boundaries. Verify that changing held-out data or labels cannot change the
   training template. Document the run and condition labelling approach and
   the path to trial amplitudes.
3. **Investigate real fUS datasets.** Fit FIR and spline designs per region,
   run and condition, and report the measurements listed below. Report memory
   and runtime separately from held-out predictive accuracy.

## Deferred work and criteria for revisiting

Defer automatic HRF learning and template selection, regularization,
prewhitening, inferential statistics and permutation orchestration.

The investigation should measure the following on real fUS data:

- **Reliability of shape.** Compare curve shape between split halves or with
  leave-one-run-out fits, separately from amplitude.
- **How much one shared shape explains.** Stack the curves across regions,
  sessions and conditions. Compare the variance explained by the first
  singular component against the reliable variance in the full set.
- **Latency differences.** Compare onset and peak timing across regions,
  sessions and conditions. A model with one shape and separate gains cannot
  capture these.

The results decide the next step:

| Finding | Next step |
| --- | --- |
| One shape with separate gains explains nearly all reliable variance | Use a fixed pooled template. No template learning is needed. |
| Shape differs reliably by region or session | Consider per-region or per-session templates, or a validated template library. |
| Shape is shared but gains differ by condition | Evaluate the common shape constraint with separate condition gains. |
| Latency differs reliably | Consider a basis that includes timing shifts, or keep flexible FIR curves. |

A later proposal can then design template learning around the sources of
variation that actually matter.
