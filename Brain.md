# Brain: K-means Cheatsheet

<a name="k-means-quick-review"></a>

## Key points

- **Goal:** partition data into $K$ clusters by minimizing within-cluster squared distance.
- **Assignment:** give each point to its nearest centroid.
- **Update:** move each centroid to the mean of its assigned points.
- **Convergence:** each assignment/update iteration does not increase the objective, but the result may be a local minimum.
- **Color quantization:** treat each pixel as a color vector and replace it with its cluster's centroid color.

## Objective

K-means minimizes the within-cluster sum of squared Euclidean distances:

$\displaystyle J = \sum_{i=1}^{N} \left\|x_i - \mu_{z_i}\right\|_2^2$

Here, $x_i$ is a data point, $z_i$ is its cluster assignment, and $\mu_{z_i}$ is that cluster's centroid.

## Lloyd's algorithm

1. Initialize $K$ centroids.
2. **Assignment step:** assign each point to its nearest centroid, $z_i = \arg\min_{k \in \{1,\ldots,K\}} \|x_i-\mu_k\|_2^2$.
3. **Update step:** replace each centroid with the mean of its assigned points, $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k}x_i$.
4. Repeat until assignments stop changing, centroid movement is small, or an iteration limit is reached.

## Image color quantization

- Represent an RGB pixel as a feature vector $x_i = [R_i,G_i,B_i]$.
- The $K$ centroids represent a reduced color palette.
- Replace every pixel with the color of its assigned centroid.
- Smaller $K$ generally gives a smaller palette but more color distortion.

## Initialization and convergence

- Different initial centroids can lead to different local minima; multiple restarts can help find a lower objective.
- The objective is non-increasing across iterations, and assignments come from a finite set, so Lloyd's algorithm eventually stabilizes (subject to tie-handling details).
- An empty cluster has no points to average. An implementation needs a policy for reinitializing or otherwise handling its centroid.

## Cost and limitations

- A typical iteration costs about $O(NKD)$ for $N$ points, $K$ clusters, and $D$ features.
- $K$ must be chosen in advance.
- Distance depends on feature scaling; features with larger numeric ranges can dominate.
- K-means is sensitive to outliers and works best when clusters are compact under the chosen distance.
- Euclidean distance in RGB is convenient, but does not perfectly model perceptual color differences.

## EM and GMM

<a name="em-gmm-quick-review"></a>

### Key points

- **Purpose:** EM replaces the hard problem of maximizing the intractable $\log \sum_z p(x,z;\theta)$ with repeatedly solving the easy complete-data MLE, by alternating posterior guesses of the latent $z$ (E-step) with a maximization of the resulting weighted log-likelihood (M-step).
- **ELBO via Jensen:** EM sidesteps the intractable $\log \sum_z$ in $\log p(x;\theta)$ by maximizing the evidence lower bound (ELBO), $\log p(x;\theta) \ge \sum_z Q(z)\log\frac{p(x,z;\theta)}{Q(z)}$, valid for any distribution $Q$ over the latent $z$.
- **E-step:** the gap between $\log p(x;\theta)$ and the ELBO equals $D_{KL}\left[Q(z) \Vert p(z\mid x;\theta)\right]$, so the bound is tight iff $Q(z) = p(z\mid x;\theta_t)$ — the posterior at the current parameters.
- **M-step:** maximizing the ELBO over $\theta$ with $Q$ fixed, the log of the ratio splits as $\sum_z Q(z)\log\frac{p(x,z;\theta)}{Q(z)} = \sum_z Q(z)\log p(x,z;\theta) - \sum_z Q(z)\log Q(z)$; the second piece (the entropy of $Q$) contains no $\theta$ and drops out of the $\arg\max$, leaving $\theta_{t+1} = \arg\max_\theta \sum_i \sum_z Q(z)\log p(x,z;\theta)$ — the expected complete-data log-likelihood.
- **Convergence:** the ELBO $F$ is tight at $\theta_t$ and a lower bound on $\ell$ everywhere, so $\ell(\theta_{t+1}) \ge F(\theta_{t+1}) \ge F(\theta_t) = \ell(\theta_t)$ — the log-likelihood never decreases.
- **Hill climbing (minorize–maximize):** EM is coordinate ascent on the ELBO — the E-step constructs a minorizing surrogate tight at $\theta_t$ (zero KL gap), the M-step jumps to the surrogate's maximizer — giving monotone ascent on the non-convex log-likelihood to a local, initialization-dependent optimum.
- **Semi-supervised EM:** with $n$ unlabeled and $\tilde n$ labeled examples, the objective is $\ell_{\mathrm{unsup}}(\theta) + \alpha\,\ell_{\mathrm{sup}}(\theta)$; the labeled term $\alpha \sum_{i=1}^{\tilde n} \log p(\tilde x^{(i)}, \tilde z^{(i)};\theta)$ needs no Jensen bound or $Q$ because $\tilde z$ is observed — the complete-data likelihood is already tractable. In the GMM M-step each labeled point enters the weighted-average updates as an $\alpha$-weighted hard assignment $\tilde w_j = \alpha\,\mathbf{1}\{\tilde z = j\}$, alongside the unlabeled points' soft responsibilities $w_j = Q(z = j)$.

## NumPy

<a name="numpy-facts"></a>

### Facts

- Broadcasting compares dimensions from right to left: dimensions are compatible if they are equal or one is `1`. A size-1 dimension expands to match the other.
- Arithmetic on fixed-width integer arrays, such as `uint8` or `int32`, can overflow or wrap when results exceed the dtype's range. Convert operands to a sufficiently wide signed or floating-point dtype before arithmetic when needed; converting afterward cannot recover an already-overflowed result.
- With a single integer-array index, its position in the brackets determines the axis it indexes: `a[idx]` indexes axis 0, while `a[:, idx]` indexes axis 1. The index array shape replaces that axis in the result, and unindexed axes remain in order.
- For example, if `a` has shape `(K, C)` and `idx` has shape `(H, W)`, then `a[idx]` has shape `(H, W, C)`.

#### Masked division and copying

- `np.divide(a, b, where=mask, out=result)` writes division results where the broadcast mask is true. Where it is false, existing values in `result` remain unchanged; there is no separate `else` argument.
- Initialize the output with the desired fallback values before masked division. `np.empty` leaves entries uninitialized, so it cannot by itself preserve previous values at masked positions.
- The output must match the broadcast result shape and support the division's dtype. Integer output arrays generally cannot hold true-division results under NumPy's default casting rules.
- Numeric NumPy arrays use `.copy()`, not `.deepcopy()`. A normal array copy provides independent numeric storage; recursive deep copying is unnecessary.
- `.copy()` preserves the original array's `dtype`: a copy of an integer array remains integer and does not automatically become floating-point. Use `.astype()` when a type conversion is needed.
- Copying an array of shape `(K, C)` costs O(KC) time and O(KC) storage. `np.empty` avoids initializing elements, but allocation is not guaranteed to be constant-time. Compare copying with the dominant operation: processing an `(H, W, C, K)` array touches O(HWCK) elements.

## ML

### General principles

- **Define the outcome first:** build the label (e.g., sign of year-over-year change → Up/Down), then build predictors only from data *before* the prediction period — no leakage from the future.
- **Fair experiments vary one thing at a time:** to compare two choices (features, algorithms), hold everything else fixed — same classifier, same hyperparameters, same data window, same CV folds. Only the factor under study changes.
- **Reuse the same CV fold object** for both experimental arms → paired comparison, lower variance in the estimated difference.
- **Report conclusions with caveats:** effect size (is a +0.005 AUC gain meaningful even if significant?), sample size, and conditionality on fixed choices (classifier, window, hyperparameters).
- **Environment ≠ code bug:** `ModuleNotFoundError` in a notebook means the *kernel's* environment lacks the package — install into that interpreter (check which one the kernel uses), not whatever `python` is on your PATH.

### Evaluation

- **AUC/AUROC:** probability the classifier ranks a random positive above a random negative. 1.0 = perfect, 0.5 = coin flip. Computed from `predict_proba`, never from hard `predict`.
- **AUC granularity on small test sets:** with $P$ positives and $N$ negatives, AUC is based on $P \times N$ pairs; each pair flip moves AUC by $1/(P \cdot N)$. Tiny folds (8 samples → 15 pairs) ⇒ wildly noisy per-fold AUCs (e.g., 0.27–0.87). That's *why* you average many folds.
- **k-fold CV:** smaller $k$ → bigger validation sets → more stable per-fold estimates; larger $k$ → more training data per fold. Stratified keeps class balance per fold.
- **Hypothesis test on fold AUCs:** regress `auc ~ model` (OLS); the model coefficient = mean difference, its p-value tests significance.
- **p-value interpretation:** p = 0.95 means the observed difference is fully consistent with chance — you *fail to find evidence* of a difference. It is NOT "95% probability it's noise," and you never *prove* the null (absence of evidence ≠ evidence of absence).
- **ROC curve reading:** each point = (FPR, TPR) at some threshold; good classifiers bow to the top-left; the diagonal = random guessing.
- **Jitter/strip plots of per-fold AUCs:** compare position (which setting is better) and overlap (is the difference noise).

### Feature engineering

- **Wide vs. tidy:** models want one row per example (pivot tidy data to entity × time-columns); plotting/grouping wants tidy (one row per observation).
- **Z-score:** $z = (x - \text{mean}) / \text{std}$ = "how many standard deviations from the mean." Mean 0, std 1 after transform. Watch operator precedence: `(x - x.mean()) / x.std()`, *not* `x - x.mean()/x.std()`.
- **Per-group standardization** (z-score within each group/region) removes the group's overall *level*, keeping only the *shape/trend* of its trajectory — tests whether level or dynamics carry the signal.
- **Differencing:** `X[:,1:] - X[:,:-1]` turns levels into period-to-period changes — another way to remove level.
- **Sanity-check features:** shapes match, no NaNs (std = 0 → NaN z-scores), and row order of X aligns exactly with y (sort both by the same key; assert it).

### Classification

#### Random forest

- **Splits on thresholds**, so it is insensitive to monotonic feature scaling *within* a feature — but per-sample (per-group) standardization changes what information exists, not just its scale, so it can matter.
- **More trees ≠ significantly better:** differences between reasonable hyperparameter settings are often within noise; test before claiming.
- **Use `predict_proba(X)[:, 1]` for ranking metrics** like ROC/AUC, not hard `predict` labels.

## Pandas

- **Strings vs. datetimes (pandas 3.x):** comparison operators coerce (`df.time >= "2014-01-01"` works), but membership does **not** — `isin([...strings])` and `query('time in @strings')` silently match nothing. Convert explicitly: `pd.to_datetime([...])`. Same for column lookup after pivoting on a datetime: use `pd.Timestamp('2017-12-01')`, not the string.
- **No chained comparisons on Series:** `df[a <= df.col < b]` fails; use `(df.col >= a) & (df.col < b)` with parentheses around each condition.
- **`groupby().transform()`** returns a Series aligned to the original rows — perfect for per-group z-scores assigned back as a column; `agg()` collapses to one row per group.
- **`pivot(index, columns, values)`** reshapes long → wide and sorts by index — exploit that for aligning X with y, and verify with an `assert`.
- **DataFrame vs. ndarray indexing:** `X[train]` with an integer array works on NumPy arrays but not DataFrames (integers = column labels). Use `.to_numpy()` or `.iloc[train]`.
- **`concat` copies data:** mutating the input frames *after* `pd.concat` does not affect the result — add label columns *before* concatenating.
- **Method names:** it's `sort_values('col')`, not `sort()`; `.where(cond, other)` keeps values where cond is True and replaces where False.

## Algorithms

### BFS and graph traversal

- **Shortest paths:** BFS explores vertices in nondecreasing distance from the source; in an unweighted graph, the first discovered target has minimum path length.
- **Queue states:** Enqueue each complete state as one item, e.g., `(node, distance)`, rather than separate components.
- **Visited timing:** Mark a vertex visited when enqueueing it to avoid duplicate queue entries and redundant exploration.
- **Goal conditions:** Define precisely when a goal is reached, including exclusions, and distinguish reaching the goal from taking a step beyond it.
- **Distance semantics:** Specify what one edge or step represents and update the counter consistently.
- **In-place visitation:** Reusing input storage for visited markers saves a separate visited structure but mutates the input.
- **Complexity:** BFS takes `O(V + E)` time and `O(V)` auxiliary space when each vertex is enqueued once with adjacency-list representation.
- **Edge cases:** Test empty inputs, unreachable goals, source equal to goal, boundary conditions, and multiple targets.

### Python

- **Safe indexing:** Check bounds before indexing; short-circuit Boolean operators can guard potentially invalid accesses.
- **Python closure scope:** Inner functions can read enclosing bindings; `nonlocal` is needed when rebinding a variable from an enclosing function scope.
