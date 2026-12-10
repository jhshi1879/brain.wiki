# Brain: K-means Cheatsheet

<a name="k-means-quick-review"></a>

## Key points

* [What is the goal of K-means?] [**Goal:** partition data into $K$ clusters by minimizing within-cluster squared distance.]
* [How does K-means assign points to clusters?] [**Assignment:** give each point to its nearest centroid.]
* [How does K-means update its centroids?] [**Update:** move each centroid to the mean of its assigned points.]
* [What happens to the K-means objective during iterations, and is the result globally optimal?] [**Convergence:** each assignment/update iteration does not increase the objective, but the result may be a local minimum.]
* [How does K-means perform color quantization?] [**Color quantization:** treat each pixel as a color vector and replace it with its cluster's centroid color.]

## Objective

* [What objective does K-means minimize?] [K-means minimizes the within-cluster sum of squared Euclidean distances: $\displaystyle J = \sum_{i=1}^{N} \left\|x_i - \mu_{z_i}\right\|_2^2$]

* [What do the symbols in the K-means objective represent?] [Here, $x_i$ is a data point, $z_i$ is its cluster assignment, and $\mu_{z_i}$ is that cluster's centroid.]

## Lloyd's algorithm

* [How does Lloyd's algorithm initialize?] [1. Initialize $K$ centroids.]
* [What happens in Lloyd's assignment step?] [2. **Assignment step:** assign each point to its nearest centroid, $z_i = \arg\min_{k \in \{1,\ldots,K\}} \|x_i-\mu_k\|_2^2$.]
* [What happens in Lloyd's update step?] [3. **Update step:** replace each centroid with the mean of its assigned points, $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k}x_i$.]
* [When does Lloyd's algorithm stop?] [4. Repeat until assignments stop changing, centroid movement is small, or an iteration limit is reached.]

## Image color quantization

* [How is an RGB pixel represented for K-means color quantization?] [Represent an RGB pixel as a feature vector $x_i = [R_i,G_i,B_i]$.]
* [What do the centroids represent in color quantization?] [The $K$ centroids represent a reduced color palette.]
* [How is each pixel changed after clustering?] [Replace every pixel with the color of its assigned centroid.]
* [How does choosing a smaller K affect the palette and distortion?] [Smaller $K$ generally gives a smaller palette but more color distortion.]

## Initialization and convergence

* [How does initialization affect K-means, and why use multiple restarts?] [Different initial centroids can lead to different local minima; multiple restarts can help find a lower objective.]
* [Why does Lloyd's algorithm eventually stabilize?] [The objective is non-increasing across iterations, and assignments come from a finite set, so Lloyd's algorithm eventually stabilizes (subject to tie-handling details).]
* [What problem does an empty cluster cause, and how should an implementation handle it?] [An empty cluster has no points to average. An implementation needs a policy for reinitializing or otherwise handling its centroid.]

## Cost and limitations

* [What is the time complexity of a typical K-means iteration?] [A typical iteration costs about $O(NKD)$ for $N$ points, $K$ clusters, and $D$ features.]
* [When must K be chosen for K-means?] [$K$ must be chosen in advance.]
* [How does feature scaling affect K-means distances?] [Distance depends on feature scaling; features with larger numeric ranges can dominate.]
* [How do outliers and cluster shape affect K-means?] [K-means is sensitive to outliers and works best when clusters are compact under the chosen distance.]
* [What is a limitation of Euclidean distance in RGB?] [Euclidean distance in RGB is convenient, but does not perfectly model perceptual color differences.]

## NumPy

<a name="numpy-facts"></a>

### Facts

* [How does NumPy broadcasting determine whether dimensions are compatible?] [Broadcasting compares dimensions from right to left: dimensions are compatible if they are equal or one is `1`. A size-1 dimension expands to match the other.]
* [What can happen during fixed-width integer arithmetic, and how can it be avoided?] [Arithmetic on fixed-width integer arrays, such as `uint8` or `int32`, can overflow or wrap when results exceed the dtype's range. Convert operands to a sufficiently wide signed or floating-point dtype before arithmetic when needed; converting afterward cannot recover an already-overflowed result.]
* [How does a single integer-array index affect the indexed axis and output shape?] [With a single integer-array index, its position in the brackets determines the axis it indexes: `a[idx]` indexes axis 0, while `a[:, idx]` indexes axis 1. The index array shape replaces that axis in the result, and unindexed axes remain in order.]
* [If a has shape (K, C) and idx has shape (H, W), what is the shape of a[idx]?] [For example, if `a` has shape `(K, C)` and `idx` has shape `(H, W)`, then `a[idx]` has shape `(H, W, C)`.]

#### Masked division and copying

* [What does np.divide do where its mask is true or false?] [`np.divide(a, b, where=mask, out=result)` writes division results where the broadcast mask is true. Where it is false, existing values in `result` remain unchanged; there is no separate `else` argument.]
* [How should the output be initialized before masked division, and why?] [Initialize the output with the desired fallback values before masked division. `np.empty` leaves entries uninitialized, so it cannot by itself preserve previous values at masked positions.]
* [What shape and dtype requirements apply to the output of masked division?] [The output must match the broadcast result shape and support the division's dtype. Integer output arrays generally cannot hold true-division results under NumPy's default casting rules.]
* [How do you make an independent copy of a numeric NumPy array?] [Numeric NumPy arrays use `.copy()`, not `.deepcopy()`. A normal array copy provides independent numeric storage; recursive deep copying is unnecessary.]
* [Does copying a NumPy array change its dtype, and how can you change the dtype?] [`.copy()` preserves the original array's `dtype`: a copy of an integer array remains integer and does not automatically become floating-point. Use `.astype()` when a type conversion is needed.]
* [What are the costs of copying an array, and how do they compare with processing a larger array?] [Copying an array of shape `(K, C)` costs O(KC) time and O(KC) storage. `np.empty` avoids initializing elements, but allocation is not guaranteed to be constant-time. Compare copying with the dominant operation: processing an `(H, W, C, K)` array touches O(HWCK) elements.]

## ML

### EM and Gaussian mixture models

* [How does the hill-climbing analogy apply to EM for a GMM?] [**EM-GMM hill-climbing:** The E-step assigns soft cluster memberships, and the M-step updates mixture weights, means, and covariances to climb (never decrease) data likelihood, potentially reaching only a local optimum.]

* [Which quantities are latent labels and which are model parameters in a GMM?] [**Latent labels vs. parameters:** In a GMM, the unknown component label $z^{(i)} \in \{1,\ldots,k\}$ is latent, whereas $\phi$, $\mu$, and $\Sigma$ are model parameters.]
* [How are observed and unobserved labels treated in semi-supervised EM?] [**Semi-supervised labels:** Observed labels $\tilde z^{(i)}$ remain fixed, so the E-step infers responsibilities only for unlabeled examples.]
* [What shared-component assumption does a semi-supervised GMM make, and when might it fail?] [**Shared components:** Semi-supervised GMMs assume labeled and unlabeled examples in the same class share $\mu_j$ and $\Sigma_j$; biased labeling can violate this assumption.]
* [What determines a Gaussian component's density?] [**Gaussian likelihood:** A component's density depends on its covariance determinant and the Mahalanobis distance of $x$ from its mean.]
* [What is the EM lower bound, when is it tight, and what does the M-step guarantee?] [**EM lower bound and convergence:** For unlabeled examples $x^{(1)},\ldots,x^{(n)}$, latent labels $z$, parameters $\theta$, and distributions $Q_i$ over $z$, the marginal log-likelihood satisfies $\ell(\theta)=\sum_i\log p(x^{(i)};\theta)\geq F(Q,\theta)=\sum_i\sum_z Q_i(z)\log\frac{p(x^{(i)},z;\theta)}{Q_i(z)}$; choosing $Q_i(z)=p(z\mid x^{(i)};\theta^{(t)})$ makes the bound tight at $\theta^{(t)}$, and maximizing it in the M-step never decreases the log-likelihood (but need not find a global maximum).]
* [How is a GMM responsibility computed in the E-step?] [**GMM E-step:** For $k$ components, mixture weights $\phi_j=p(z^{(i)}=j)$, and Gaussian densities $\mathcal N(x;\mu_j,\Sigma_j)$, the responsibility computed using the current parameters $\theta^{(t)}$ is $w_j^{(i)}=p(z^{(i)}=j\mid x^{(i)};\theta^{(t)})=\frac{\phi_j^{(t)}\mathcal N(x^{(i)};\mu_j^{(t)},\Sigma_j^{(t)})}{\sum_{\ell=1}^{k}\phi_\ell^{(t)}\mathcal N(x^{(i)};\mu_\ell^{(t)},\Sigma_\ell^{(t)})}$.]
* [How are the weights, means, and covariances updated in the classical GMM M-step?] [**Classical GMM M-step:** For $n$ unlabeled examples and $N_j=\sum_{i=1}^{n}w_j^{(i)}>0$, update $\phi_j=N_j/n$, $\mu_j=\frac{1}{N_j}\sum_i w_j^{(i)}x^{(i)}$, and $\Sigma_j=\frac{1}{N_j}\sum_i w_j^{(i)}(x^{(i)}-\mu_j)(x^{(i)}-\mu_j)^T$, using the updated mean in the covariance; semi-supervised updates also include labeled examples.]

### General principles

* [How should you define outcomes and predictors to avoid data leakage?] [**Define the outcome first:** build the label (e.g., sign of year-over-year change → Up/Down), then build predictors only from data *before* the prediction period — no leakage from the future.]
* [How do you fairly compare two experimental choices?] [**Fair experiments vary one thing at a time:** to compare two choices (features, algorithms), hold everything else fixed — same classifier, same hyperparameters, same data window, same CV folds. Only the factor under study changes.]
* [Why reuse the same cross-validation folds across experimental arms?] [**Reuse the same CV fold object** for both experimental arms → paired comparison, lower variance in the estimated difference.]
* [What caveats should accompany an experimental conclusion?] [**Report conclusions with caveats:** effect size (is a +0.005 AUC gain meaningful even if significant?), sample size, and conditionality on fixed choices (classifier, window, hyperparameters).]
* [What does a notebook ModuleNotFoundError indicate, and where should the package be installed?] [**Environment ≠ code bug:** `ModuleNotFoundError` in a notebook means the *kernel's* environment lacks the package — install into that interpreter (check which one the kernel uses), not whatever `python` is on your PATH.]

### Evaluation

* [What does AUC measure, and which predictions should be used to compute it?] [**AUC/AUROC:** probability the classifier ranks a random positive above a random negative. 1.0 = perfect, 0.5 = coin flip. Computed from `predict_proba`, never from hard `predict`.]
* [Why can AUC estimates be noisy on small test sets?] [**AUC granularity on small test sets:** with $P$ positives and $N$ negatives, AUC is based on $P \times N$ pairs; each pair flip moves AUC by $1/(P \cdot N)$. Tiny folds (8 samples → 15 pairs) ⇒ wildly noisy per-fold AUCs (e.g., 0.27–0.87). That's *why* you average many folds.]
* [How does the choice of k affect k-fold cross-validation, and what does stratification preserve?] [**k-fold CV:** smaller $k$ → bigger validation sets → more stable per-fold estimates; larger $k$ → more training data per fold. Stratified keeps class balance per fold.]
* [How can an OLS regression compare fold AUCs between models?] [**Hypothesis test on fold AUCs:** regress `auc ~ model` (OLS); the model coefficient = mean difference, its p-value tests significance.]
* [How should a p-value of 0.95 be interpreted?] [**p-value interpretation:** p = 0.95 means the observed difference is fully consistent with chance — you *fail to find evidence* of a difference. It is NOT "95% probability it's noise," and you never *prove* the null (absence of evidence ≠ evidence of absence).]
* [What do the points and diagonal of an ROC curve represent?] [**ROC curve reading:** each point = (FPR, TPR) at some threshold; good classifiers bow to the top-left; the diagonal = random guessing.]
* [How do you compare models using jitter or strip plots of per-fold AUCs?] [**Jitter/strip plots of per-fold AUCs:** compare position (which setting is better) and overlap (is the difference noise).]

### Feature engineering

* [When should data be wide versus tidy?] [**Wide vs. tidy:** models want one row per example (pivot tidy data to entity × time-columns); plotting/grouping wants tidy (one row per observation).]
* [What is a z-score, and what precedence error should be avoided when computing it?] [**Z-score:** $z = (x - \text{mean}) / \text{std}$ = "how many standard deviations from the mean." Mean 0, std 1 after transform. Watch operator precedence: `(x - x.mean()) / x.std()`, *not* `x - x.mean()/x.std()`.]
* [What information does per-group standardization remove and retain?] [**Per-group standardization** (z-score within each group/region) removes the group's overall *level*, keeping only the *shape/trend* of its trajectory — tests whether level or dynamics carry the signal.]
* [What does differencing adjacent features accomplish?] [**Differencing:** `X[:,1:] - X[:,:-1]` turns levels into period-to-period changes — another way to remove level.]
* [What feature checks should be performed before modeling?] [**Sanity-check features:** shapes match, no NaNs (std = 0 → NaN z-scores), and row order of X aligns exactly with y (sort both by the same key; assert it).]

### Classification

#### Random forest

* [How does feature scaling affect random forest splits, and why can per-group standardization still matter?] [**Splits on thresholds**, so it is insensitive to monotonic feature scaling *within* a feature — but per-sample (per-group) standardization changes what information exists, not just its scale, so it can matter.]
* [Does adding more trees necessarily improve a random forest significantly?] [**More trees ≠ significantly better:** differences between reasonable hyperparameter settings are often within noise; test before claiming.]
* [Which random forest output should be used for ranking metrics?] [**Use `predict_proba(X)[:, 1]` for ranking metrics** like ROC/AUC, not hard `predict` labels.]

## Pandas

* [How do pandas 3.x datetime comparisons differ from membership and column lookup?] [**Strings vs. datetimes (pandas 3.x):** comparison operators coerce (`df.time >= "2014-01-01"` works), but membership does **not** — `isin([...strings])` and `query('time in @strings')` silently match nothing. Convert explicitly: `pd.to_datetime([...])`. Same for column lookup after pivoting on a datetime: use `pd.Timestamp('2017-12-01')`, not the string.]
* [How should range comparisons be written for a pandas Series?] [**No chained comparisons on Series:** `df[a <= df.col < b]` fails; use `(df.col >= a) & (df.col < b)` with parentheses around each condition.]
* [What does groupby().transform() return, and how does it differ from agg()?] [**`groupby().transform()`** returns a Series aligned to the original rows — perfect for per-group z-scores assigned back as a column; `agg()` collapses to one row per group.]
* [What does pandas pivot do, and how can it help align features and labels?] [**`pivot(index, columns, values)`** reshapes long → wide and sorts by index — exploit that for aligning X with y, and verify with an `assert`.]
* [How does integer-array indexing differ between DataFrames and NumPy arrays?] [**DataFrame vs. ndarray indexing:** `X[train]` with an integer array works on NumPy arrays but not DataFrames (integers = column labels). Use `.to_numpy()` or `.iloc[train]`.]
* [How does pandas concat affect later mutations of its input frames?] [**`concat` copies data:** mutating the input frames *after* `pd.concat` does not affect the result — add label columns *before* concatenating.]
* [How do you sort a DataFrame by a column, and what does where do?] [**Method names:** it's `sort_values('col')`, not `sort()`; `.where(cond, other)` keeps values where cond is True and replaces where False.]

## Algorithms

### BFS and graph traversal

* [Why does BFS find shortest paths in an unweighted graph?] [**Shortest paths:** BFS explores vertices in nondecreasing distance from the source; in an unweighted graph, the first discovered target has minimum path length.]
* [How should a complete BFS state be placed in the queue?] [**Queue states:** Enqueue each complete state as one item, e.g., `(node, distance)`, rather than separate components.]
* [When should BFS mark a vertex visited, and why?] [**Visited timing:** Mark a vertex visited when enqueueing it to avoid duplicate queue entries and redundant exploration.]
* [How should goal conditions be defined for a traversal?] [**Goal conditions:** Define precisely when a goal is reached, including exclusions, and distinguish reaching the goal from taking a step beyond it.]
* [What should a traversal's distance counter represent?] [**Distance semantics:** Specify what one edge or step represents and update the counter consistently.]
* [What is the tradeoff of storing visited markers in the input?] [**In-place visitation:** Reusing input storage for visited markers saves a separate visited structure but mutates the input.]
* [What are the time and space complexities of BFS?] [**Complexity:** BFS takes `O(V + E)` time and `O(V)` auxiliary space when each vertex is enqueued once with adjacency-list representation.]
* [Which edge cases should graph traversal tests cover?] [**Edge cases:** Test empty inputs, unreachable goals, source equal to goal, boundary conditions, and multiple targets.]

### Python

* [How can bounds checks and short-circuiting make indexing safe?] [**Safe indexing:** Check bounds before indexing; short-circuit Boolean operators can guard potentially invalid accesses.]
* [When does an inner Python function need nonlocal?] [**Python closure scope:** Inner functions can read enclosing bindings; `nonlocal` is needed when rebinding a variable from an enclosing function scope.]
