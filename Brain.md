# Brain Cheatsheet

<a name="k-means-quick-review"></a>

## Key points

* <details>
  <summary>What is the goal of K-means?</summary>

  **Goal:** partition data into $K$ clusters by minimizing within-cluster squared distance.

  </details>
* <details>
  <summary>How does K-means assign points to clusters?</summary>

  **Assignment:** give each point to its nearest centroid.

  </details>
* <details>
  <summary>How does K-means update its centroids?</summary>

  **Update:** move each centroid to the mean of its assigned points.

  </details>
* <details>
  <summary>What happens to the K-means objective during iterations, and is the result globally optimal?</summary>

  **Convergence:** each assignment/update iteration does not increase the objective, but the result may be a local minimum.

  </details>
* <details>
  <summary>How does K-means perform color quantization?</summary>

  **Color quantization:** treat each pixel as a color vector and replace it with its cluster's centroid color.

  </details>

## Objective

* <details>
  <summary>What objective does K-means minimize?</summary>

  K-means minimizes the within-cluster sum of squared Euclidean distances: $\displaystyle J = \sum_{i=1}^{N} \left\|x_i - \mu_{z_i}\right\|_2^2$

  </details>

* <details>
  <summary>What do the symbols in the K-means objective represent?</summary>

  Here, $x_i$ is a data point, $z_i$ is its cluster assignment, and $\mu_{z_i}$ is that cluster's centroid.

  </details>

## Lloyd's algorithm

* <details>
  <summary>How does Lloyd&#x27;s algorithm initialize?</summary>

  1. Initialize $K$ centroids.

  </details>
* <details>
  <summary>What happens in Lloyd&#x27;s assignment step?</summary>

  2. **Assignment step:** assign each point to its nearest centroid, $z_i = \arg\min_{k \in \{1,\ldots,K\}} \|x_i-\mu_k\|_2^2$.

  </details>
* <details>
  <summary>What happens in Lloyd&#x27;s update step?</summary>

  3. **Update step:** replace each centroid with the mean of its assigned points, $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k}x_i$.

  </details>
* <details>
  <summary>When does Lloyd&#x27;s algorithm stop?</summary>

  4. Repeat until assignments stop changing, centroid movement is small, or an iteration limit is reached.

  </details>

## Image color quantization

* <details>
  <summary>How is an RGB pixel represented for K-means color quantization?</summary>

  Represent an RGB pixel as a feature vector $x_i = [R_i,G_i,B_i]$.

  </details>
* <details>
  <summary>What do the centroids represent in color quantization?</summary>

  The $K$ centroids represent a reduced color palette.

  </details>
* <details>
  <summary>How is each pixel changed after clustering?</summary>

  Replace every pixel with the color of its assigned centroid.

  </details>
* <details>
  <summary>How does choosing a smaller K affect the palette and distortion?</summary>

  Smaller $K$ generally gives a smaller palette but more color distortion.

  </details>

## Initialization and convergence

* <details>
  <summary>How does initialization affect K-means, and why use multiple restarts?</summary>

  Different initial centroids can lead to different local minima; multiple restarts can help find a lower objective.

  </details>
* <details>
  <summary>Why does Lloyd&#x27;s algorithm eventually stabilize?</summary>

  The objective is non-increasing across iterations, and assignments come from a finite set, so Lloyd's algorithm eventually stabilizes (subject to tie-handling details).

  </details>
* <details>
  <summary>What problem does an empty cluster cause, and how should an implementation handle it?</summary>

  An empty cluster has no points to average. An implementation needs a policy for reinitializing or otherwise handling its centroid.

  </details>

## Cost and limitations

* <details>
  <summary>What is the time complexity of a typical K-means iteration?</summary>

  A typical iteration costs about $O(NKD)$ for $N$ points, $K$ clusters, and $D$ features.

  </details>
* <details>
  <summary>When must K be chosen for K-means?</summary>

  $K$ must be chosen in advance.

  </details>
* <details>
  <summary>How does feature scaling affect K-means distances?</summary>

  Distance depends on feature scaling; features with larger numeric ranges can dominate.

  </details>
* <details>
  <summary>How do outliers and cluster shape affect K-means?</summary>

  K-means is sensitive to outliers and works best when clusters are compact under the chosen distance.

  </details>
* <details>
  <summary>What is a limitation of Euclidean distance in RGB?</summary>

  Euclidean distance in RGB is convenient, but does not perfectly model perceptual color differences.

  </details>

## NumPy

<a name="numpy-facts"></a>

### Facts

* <details>
  <summary>How does NumPy broadcasting determine whether dimensions are compatible?</summary>

  Broadcasting compares dimensions from right to left: dimensions are compatible if they are equal or one is `1`. A size-1 dimension expands to match the other.

  </details>
* <details>
  <summary>What can happen during fixed-width integer arithmetic, and how can it be avoided?</summary>

  Arithmetic on fixed-width integer arrays, such as `uint8` or `int32`, can overflow or wrap when results exceed the dtype's range. Convert operands to a sufficiently wide signed or floating-point dtype before arithmetic when needed; converting afterward cannot recover an already-overflowed result.

  </details>
* <details>
  <summary>How does a single integer-array index affect the indexed axis and output shape?</summary>

  With a single integer-array index, its position in the brackets determines the axis it indexes: `a[idx]` indexes axis 0, while `a[:, idx]` indexes axis 1. The index array shape replaces that axis in the result, and unindexed axes remain in order.

  </details>
* <details>
  <summary>If a has shape (K, C) and idx has shape (H, W), what is the shape of a[idx]?</summary>

  For example, if `a` has shape `(K, C)` and `idx` has shape `(H, W)`, then `a[idx]` has shape `(H, W, C)`.

  </details>

#### Masked division and copying

* <details>
  <summary>What does np.divide do where its mask is true or false?</summary>

  `np.divide(a, b, where=mask, out=result)` writes division results where the broadcast mask is true. Where it is false, existing values in `result` remain unchanged; there is no separate `else` argument.

  </details>
* <details>
  <summary>How should the output be initialized before masked division, and why?</summary>

  Initialize the output with the desired fallback values before masked division. `np.empty` leaves entries uninitialized, so it cannot by itself preserve previous values at masked positions.

  </details>
* <details>
  <summary>What shape and dtype requirements apply to the output of masked division?</summary>

  The output must match the broadcast result shape and support the division's dtype. Integer output arrays generally cannot hold true-division results under NumPy's default casting rules.

  </details>
* <details>
  <summary>How do you make an independent copy of a numeric NumPy array?</summary>

  Numeric NumPy arrays use `.copy()`, not `.deepcopy()`. A normal array copy provides independent numeric storage; recursive deep copying is unnecessary.

  </details>
* <details>
  <summary>Does copying a NumPy array change its dtype, and how can you change the dtype?</summary>

  `.copy()` preserves the original array's `dtype`: a copy of an integer array remains integer and does not automatically become floating-point. Use `.astype()` when a type conversion is needed.

  </details>
* <details>
  <summary>What are the costs of copying an array, and how do they compare with processing a larger array?</summary>

  Copying an array of shape `(K, C)` costs O(KC) time and O(KC) storage. `np.empty` avoids initializing elements, but allocation is not guaranteed to be constant-time. Compare copying with the dominant operation: processing an `(H, W, C, K)` array touches O(HWCK) elements.

  </details>

## Numerical stability

* <details>
  <summary>How can algebraically equivalent expressions improve numerical stability?</summary>

  Choose expressions that avoid extreme intermediate values, evaluating each only where it is safe.

  </details>

## ML

### Expectation-maximization (EM)

* <details>
  <summary>What is expectation-maximization (EM)?</summary>

  An iterative algorithm for estimating parameters in models with latent variables by alternating E-steps and M-steps.

  </details>
* <details>
  <summary>What happens in the E-step?</summary>

  Compute each point's responsibilities using the current mixture weights, means, and covariances.

  </details>
* <details>
  <summary>What happens in the M-step?</summary>

  Update mixture weights, means, and covariances using the responsibilities as weights.

  </details>
* <details>
  <summary>What is the marginal likelihood?</summary>

  The probability of the observed data after summing over the unknown component labels; EM aims to increase its logarithm. (i.e. $p(X;\theta)=\sum_Z p(X,Z;\theta)=\prod_{i=1}^{n}\sum_{j=1}^{K}\phi_j\mathcal N(x^{(i)};\mu_j,\Sigma_j)$ for independent GMM observations.)

  For independent examples, with $z^{(i)}$ the hidden component label, $\displaystyle p(X;\theta)=\prod_{i=1}^{n}\sum_{z^{(i)}=1}^{K}p(x^{(i)},z^{(i)};\theta)=\prod_{i=1}^{n}\sum_{j=1}^{K}\phi_j\mathcal N(x^{(i)};\mu_j,\Sigma_j)$.

  The **log-likelihood** is $\displaystyle \ell(\theta)=\sum_{i=1}^{n}\log\sum_{z^{(i)}=1}^{K}p(x^{(i)},z^{(i)};\theta)$.

  </details>
* <details>
  <summary>What is the EM lower bound?</summary>

  A quantity bounded above by the log-likelihood; the E-step makes it tight at the current parameters, and the M-step maximizes it.

  $\displaystyle \ell(\theta)=\sum_{i=1}^{n}\log p(x^{(i)};\theta)\geq F(Q,\theta)=\sum_{i=1}^{n}\sum_z Q_i(z)\log\frac{p(x^{(i)},z;\theta)}{Q_i(z)}$.

  </details>
* <details>
  <summary>What does EM guarantee about convergence?</summary>

  Each exact EM iteration **does not decrease** the observed-data log-likelihood, but it need not find a global optimum.

  </details>
* <details>
  <summary>What is the EM lower bound, when is it tight, and what does the M-step guarantee?</summary>

  **EM lower bound and convergence:** For unlabeled examples $x^{(1)},\ldots,x^{(n)}$, latent labels $z$, parameters $\theta$, and distributions $Q_i$ over $z$, the marginal log-likelihood satisfies $\ell(\theta)=\sum_i\log p(x^{(i)};\theta)\geq F(Q,\theta)=\sum_i\sum_z Q_i(z)\log\frac{p(x^{(i)},z;\theta)}{Q_i(z)}$; choosing $Q_i(z)=p(z\mid x^{(i)};\theta^{(t)})$ makes the bound tight at $\theta^{(t)}$, and maximizing it in the M-step never decreases the log-likelihood (but need not find a global maximum).

  </details>

### Gaussian mixture models (GMM)

* <details>
  <summary>What is a Gaussian mixture model (GMM)?</summary>

  A probability model representing data as a weighted mixture of Gaussian components: $p(x)=\sum_{j=1}^{K}\phi_j\mathcal N(x;\mu_j,\Sigma_j)$.

  </details>
* <details>
  <summary>What is a latent variable?</summary>

  An unobserved variable; in a GMM, $z^{(i)}$ identifies the component that generated point $x^{(i)}$.

  </details>
* <details>
  <summary>What are mixture weights?</summary>

  $\phi_j=P(z=j)$ is the prior probability of component $j$; $\phi_j\geq 0$ and $\sum_j\phi_j=1$.

  </details>
* <details>
  <summary>What are the Gaussian parameters?</summary>

  $\mu_j$ is component $j$'s mean, and $\Sigma_j$ is its covariance matrix, describing its spread and orientation.

  </details>
* <details>
  <summary>What is a responsibility?</summary>

  $w_j^{(i)}=P(z^{(i)}=j\mid x^{(i)};\theta)$ is the posterior probability that component $j$ generated point $i$: its **soft assignment**.

  </details>
* <details>
  <summary>How does the hill-climbing analogy apply to EM for a GMM?</summary>

  **EM-GMM hill-climbing:** The E-step assigns soft cluster memberships, and the M-step updates mixture weights, means, and covariances to climb (never decrease) data likelihood, potentially reaching only a local optimum.

  </details>
* <details>
  <summary>Which quantities are latent labels and which are model parameters in a GMM?</summary>

  **Latent labels vs. parameters:** In a GMM, the unknown component label $z^{(i)} \in \{1,\ldots,k\}$ is latent, whereas $\phi$, $\mu$, and $\Sigma$ are model parameters.

  </details>
* <details>
  <summary>How are observed and unobserved labels treated in semi-supervised EM?</summary>

  **Semi-supervised labels:** Observed labels $\tilde z^{(i)}$ remain fixed, so the E-step infers responsibilities only for unlabeled examples.

  </details>
* <details>
  <summary>What shared-component assumption does a semi-supervised GMM make, and when might it fail?</summary>

  **Shared components:** Semi-supervised GMMs assume labeled and unlabeled examples in the same class share $\mu_j$ and $\Sigma_j$; biased labeling can violate this assumption.

  </details>
* <details>
  <summary>What determines a Gaussian component&#x27;s density?</summary>

  **Gaussian likelihood:** A component's density depends on its covariance determinant and the Mahalanobis distance of $x$ from its mean.

  </details>
* <details>
  <summary>How is a GMM responsibility computed in the E-step?</summary>

  **GMM E-step:** For $k$ components, mixture weights $\phi_j=p(z^{(i)}=j)$, and Gaussian densities $\mathcal N(x;\mu_j,\Sigma_j)$, the responsibility computed using the current parameters $\theta^{(t)}$ is $w_j^{(i)}=p(z^{(i)}=j\mid x^{(i)};\theta^{(t)})=\frac{\phi_j^{(t)}\mathcal N(x^{(i)};\mu_j^{(t)},\Sigma_j^{(t)})}{\sum_{\ell=1}^{k}\phi_\ell^{(t)}\mathcal N(x^{(i)};\mu_\ell^{(t)},\Sigma_\ell^{(t)})}$.

  </details>
* <details>
  <summary>How are the weights, means, and covariances updated in the classical GMM M-step?</summary>

  **Classical GMM M-step:** For $n$ unlabeled examples and $N_j=\sum_{i=1}^{n}w_j^{(i)}>0$, update $\phi_j=N_j/n$, $\mu_j=\frac{1}{N_j}\sum_i w_j^{(i)}x^{(i)}$, and $\Sigma_j=\frac{1}{N_j}\sum_i w_j^{(i)}(x^{(i)}-\mu_j)(x^{(i)}-\mu_j)^T$, using the updated mean in the covariance; semi-supervised updates also include labeled examples.

  </details>

### Exponential families and generalized linear models (GLMs)

* <details>
  <summary>What do the first and second derivatives of the log-partition function represent?</summary>

  **Exponential-family structure:** The gradient of the log-partition function is the expectation of the sufficient statistic; its Hessian is the statistic's covariance (variance in the scalar case).

  </details>
* <details>
  <summary>Why is the log-partition function convex?</summary>

  Its Hessian is a covariance matrix, which is positive semidefinite.

  </details>
* <details>
  <summary>How does a GLM relate the natural parameter to the input features?</summary>

  In a canonical GLM, the natural parameter is a linear feature score: $\eta=\theta^T x$.

  </details>
* <details>
  <summary>What is a canonical response function?</summary>

  For a scalar response with sufficient statistic $T(y)=y$, it maps the natural parameter to the predicted mean: $h_\theta(x)=E[y\mid x]=A'(\theta^T x)$, where $A$ is the log-partition function.

  </details>
* <details>
  <summary>How does prediction error appear in the SGD update for a canonical GLM?</summary>

  For $T(y)=y$, an SGD step maximizing log-likelihood updates $\theta$ by $\alpha(y-h_\theta(x))x$, where $\alpha$ is the learning rate.

  </details>

### General principles

* <details>
  <summary>How can regularization affect generalization?</summary>

  **Regularization:** can reduce overfitting and improve generalization, e.g., the MNIST run's train–dev accuracy gap narrowed.

  </details>
* <details>
  <summary>How should you assess a model's generalization?</summary>

  **Generalization:** evaluate on held-out data and treat an improvement from a single run as tentative.

  </details>
* <details>
  <summary>How should you define outcomes and predictors to avoid data leakage?</summary>

  **Define the outcome first:** build the label (e.g., sign of year-over-year change → Up/Down), then build predictors only from data *before* the prediction period — no leakage from the future.

  </details>
* <details>
  <summary>How do you fairly compare two experimental choices?</summary>

  **Fair experiments vary one thing at a time:** to compare two choices (features, algorithms), hold everything else fixed — same classifier, same hyperparameters, same data window, same CV folds. Only the factor under study changes.

  </details>
* <details>
  <summary>Why reuse the same cross-validation folds across experimental arms?</summary>

  **Reuse the same CV fold object** for both experimental arms → paired comparison, lower variance in the estimated difference.

  </details>
* <details>
  <summary>What caveats should accompany an experimental conclusion?</summary>

  **Report conclusions with caveats:** effect size (is a +0.005 AUC gain meaningful even if significant?), sample size, and conditionality on fixed choices (classifier, window, hyperparameters).

  </details>
* <details>
  <summary>What does a notebook ModuleNotFoundError indicate, and where should the package be installed?</summary>

  **Environment ≠ code bug:** `ModuleNotFoundError` in a notebook means the *kernel's* environment lacks the package — install into that interpreter (check which one the kernel uses), not whatever `python` is on your PATH.

  </details>

### Neural networks and backpropagation

* <details>
  <summary>What do hidden layers learn?</summary>

  Hidden layers can learn useful representations, such as features of handwritten digits.

  </details>
* <details>
  <summary>What do nonlinear activations enable?</summary>

  Nonlinear activations enable nonlinear decision boundaries; step units can combine to enclose a triangular region.

  </details>
* <details>
  <summary>What does neural-network training minimize?</summary>

  Training minimizes a chosen loss, such as cross-entropy for MNIST or squared loss for a simple network.

  </details>
* <details>
  <summary>Can perfect accuracy coexist with nonzero loss?</summary>

  Yes. Predicting 0.62 for a positive example is correct after thresholding at 0.5 but still incurs squared loss.

  </details>
* <details>
  <summary>How can regularization help generalization?</summary>

  Regularization can improve generalization; in the MNIST run, the train–dev accuracy gap narrowed.

  </details>
* <details>
  <summary>How should generalization be evaluated?</summary>

  Use held-out data and treat improvements from a single run as tentative.

  </details>
* <details>
  <summary>How does nonlinear supervised learning differ from linear supervised learning?</summary>

  **Nonlinear supervised learning:** replace linear predictors with parameterized nonlinear functions and minimize average loss over training examples.

  </details>
* <details>
  <summary>Which losses are commonly used for regression and multiclass classification?</summary>

  **Regression:** use squared error for real-valued targets. **Multiclass classification:** map inputs to logits, then apply softmax and cross-entropy or negative log-likelihood loss.

  </details>
* <details>
  <summary>What does neural-network training optimize?</summary>

  **Training objective:** training minimizes a chosen loss, e.g., cross-entropy for MNIST or squared loss for a simple binary network, rather than directly maximizing accuracy.

  </details>
* <details>
  <summary>Can perfect accuracy coexist with nonzero loss?</summary>

  **Accuracy vs. loss:** a prediction of $0.62$ for a positive example is correct after thresholding at $0.5$ but still incurs squared loss.

  </details>
* <details>
  <summary>Why does neural-network training use gradient descent or SGD, and how are gradients computed?</summary>

  **Non-convex optimization:** neural-network loss landscapes are generally non-convex, so training iteratively applies gradient descent or stochastic/mini-batch SGD using gradients computed by backpropagation.

  </details>
* <details>
  <summary>How are neural-network layers constructed?</summary>

  **MLP layers:** compose weight-matrix and bias linear transformations with scalar nonlinear activations such as ReLU, sigmoid, tanh, or GELU.

  </details>
* <details>
  <summary>What do hidden layers learn?</summary>

  **Hidden representations:** hidden layers learn representations that make classes easier to separate, e.g., features of handwritten digits.

  </details>
* <details>
  <summary>Why are nonlinear activations useful?</summary>

  **Nonlinear boundaries:** nonlinear activations enable nonlinear decision boundaries, e.g., step units can combine to enclose a triangular region.

  </details>
* <details>
  <summary>What is the purpose of a residual block?</summary>

  **Residual networks:** add skip connections so a block learns the residual difference while preserving dimensions across stacked layers.

  </details>
* <details>
  <summary>How do normalization and convolution differ?</summary>

  **Normalization:** LayerNorm and RMSNorm normalize across features and use learnable scale and shift parameters for training stability. **Convolution:** uses structured sparse shared filters, primarily for spatial data.

  </details>
* <details>
  <summary>What is the computational complexity of backpropagation?</summary>

  **Backpropagation complexity:** differentiates a scalar loss with respect to parameters in $O(n)$ time for a differentiable computation circuit of size $n$, matching the forward-circuit scale.

  </details>
* <details>
  <summary>Why is the backward chain rule local and Markovian?</summary>

  **Local backward pass:** an earlier variable's gradient requires only the downstream gradient and the local function derivative, not the full forward-history state.

  </details>
* <details>
  <summary>What gradients are produced by a linear layer u = Wz + b?</summary>

  **Linear-layer backpropagation:** pass $W^\top$ times the downstream gradient back to $z$; for one example, each parameter gradient is the outer product of the downstream gradient and $z$.

  </details>
* <details>
  <summary>How does backpropagation handle an element-wise activation u = sigma(z)?</summary>

  **Element-wise activation:** multiply the downstream gradient element-wise by $\sigma'(z)$.

  </details>
* <details>
  <summary>How can differentiating through a computation enable higher-order derivatives?</summary>

  **Higher-order differentiation:** differentiating through a differentiable computation enables Hessian-vector products and efficient higher-order gradient calculations.

  </details>

### Evaluation

* <details>
  <summary>What does AUC measure, and which predictions should be used to compute it?</summary>

  **AUC/AUROC:** probability the classifier ranks a random positive above a random negative. 1.0 = perfect, 0.5 = coin flip. Computed from `predict_proba`, never from hard `predict`.

  </details>
* <details>
  <summary>Why can AUC estimates be noisy on small test sets?</summary>

  **AUC granularity on small test sets:** with $P$ positives and $N$ negatives, AUC is based on $P \times N$ pairs; each pair flip moves AUC by $1/(P \cdot N)$. Tiny folds (8 samples → 15 pairs) ⇒ wildly noisy per-fold AUCs (e.g., 0.27–0.87). That's *why* you average many folds.

  </details>
* <details>
  <summary>How does the choice of k affect k-fold cross-validation, and what does stratification preserve?</summary>

  **k-fold CV:** smaller $k$ → bigger validation sets → more stable per-fold estimates; larger $k$ → more training data per fold. Stratified keeps class balance per fold.

  </details>
* <details>
  <summary>How can an OLS regression compare fold AUCs between models?</summary>

  **Hypothesis test on fold AUCs:** regress `auc ~ model` (OLS); the model coefficient = mean difference, its p-value tests significance.

  </details>
* <details>
  <summary>How should a p-value of 0.95 be interpreted?</summary>

  **p-value interpretation:** p = 0.95 means the observed difference is fully consistent with chance — you *fail to find evidence* of a difference. It is NOT "95% probability it's noise," and you never *prove* the null (absence of evidence ≠ evidence of absence).

  </details>
* <details>
  <summary>What do the points and diagonal of an ROC curve represent?</summary>

  **ROC curve reading:** each point = (FPR, TPR) at some threshold; good classifiers bow to the top-left; the diagonal = random guessing.

  </details>
* <details>
  <summary>How do you compare models using jitter or strip plots of per-fold AUCs?</summary>

  **Jitter/strip plots of per-fold AUCs:** compare position (which setting is better) and overlap (is the difference noise).

  </details>

### Feature engineering

* <details>
  <summary>When should data be wide versus tidy?</summary>

  **Wide vs. tidy:** models want one row per example (pivot tidy data to entity × time-columns); plotting/grouping wants tidy (one row per observation).

  </details>
* <details>
  <summary>What is a z-score, and what precedence error should be avoided when computing it?</summary>

  **Z-score:** $z = (x - \text{mean}) / \text{std}$ = "how many standard deviations from the mean." Mean 0, std 1 after transform. Watch operator precedence: `(x - x.mean()) / x.std()`, *not* `x - x.mean()/x.std()`.

  </details>
* <details>
  <summary>What information does per-group standardization remove and retain?</summary>

  **Per-group standardization** (z-score within each group/region) removes the group's overall *level*, keeping only the *shape/trend* of its trajectory — tests whether level or dynamics carry the signal.

  </details>
* <details>
  <summary>What does differencing adjacent features accomplish?</summary>

  **Differencing:** `X[:,1:] - X[:,:-1]` turns levels into period-to-period changes — another way to remove level.

  </details>
* <details>
  <summary>What feature checks should be performed before modeling?</summary>

  **Sanity-check features:** shapes match, no NaNs (std = 0 → NaN z-scores), and row order of X aligns exactly with y (sort both by the same key; assert it).

  </details>

### Classification

#### Multiclass

- One-hot encoding represents a $K$-class label as a length-$K$ vector with a single 1; this aligns the target with the predicted class-probability distribution for cross-entropy without imposing an artificial order on class IDs.
- A one-hot target is a standard basis vector $e_c$, so cross-entropy $-y^\top\log p$ selects the true class's log-probability coordinate; a soft target $y=\sum_j y_j e_j$ instead forms a weighted combination of those coordinates.
- **Softmax and two-class collapse:** Softmax normalizes exponentiated class scores into probabilities and reduces to binary logistic regression with two classes. ([37:36](https://www.youtube.com/watch?t=2256s)–[39:11](https://www.youtube.com/watch?t=2351s), [47:00](https://www.youtube.com/watch?t=2820s)–[47:19](https://www.youtube.com/watch?t=2839s), [53:11](https://www.youtube.com/watch?t=3191s)–[53:42](https://www.youtube.com/watch?t=3222s))
- **Cross-entropy and label smoothing:** Maximum-likelihood training for multiclass labels gives cross-entropy loss; label smoothing replaces one-hot $y$ with a softened target $q$ to regularize against overconfidence, changing the SGD logit gradient from $p-y$ to $p-q$ so confident predictions still receive a corrective signal. ([1:00:20](https://www.youtube.com/watch?t=3620s)–[1:01:54](https://www.youtube.com/watch?t=3714s), [1:05:00](https://www.youtube.com/watch?t=3900s)–[1:05:35](https://www.youtube.com/watch?t=3935s), [1:11:18](https://www.youtube.com/watch?t=4278s)–[1:12:27](https://www.youtube.com/watch?t=4347s))

#### Random forest

* <details>
  <summary>How does feature scaling affect random forest splits, and why can per-group standardization still matter?</summary>

  **Splits on thresholds**, so it is insensitive to monotonic feature scaling *within* a feature — but per-sample (per-group) standardization changes what information exists, not just its scale, so it can matter.

  </details>
* <details>
  <summary>Does adding more trees necessarily improve a random forest significantly?</summary>

  **More trees ≠ significantly better:** differences between reasonable hyperparameter settings are often within noise; test before claiming.

  </details>
* <details>
  <summary>Which random forest output should be used for ranking metrics?</summary>

  **Use `predict_proba(X)[:, 1]` for ranking metrics** like ROC/AUC, not hard `predict` labels.

  </details>

## Pandas

* <details>
  <summary>How do pandas 3.x datetime comparisons differ from membership and column lookup?</summary>

  **Strings vs. datetimes (pandas 3.x):** comparison operators coerce (`df.time >= "2014-01-01"` works), but membership does **not** — `isin([...strings])` and `query('time in @strings')` silently match nothing. Convert explicitly: `pd.to_datetime([...])`. Same for column lookup after pivoting on a datetime: use `pd.Timestamp('2017-12-01')`, not the string.

  </details>
* <details>
  <summary>How should range comparisons be written for a pandas Series?</summary>

  **No chained comparisons on Series:** `df[a <= df.col < b]` fails; use `(df.col >= a) & (df.col < b)` with parentheses around each condition.

  </details>
* <details>
  <summary>What does groupby().transform() return, and how does it differ from agg()?</summary>

  **`groupby().transform()`** returns a Series aligned to the original rows — perfect for per-group z-scores assigned back as a column; `agg()` collapses to one row per group.

  </details>
* <details>
  <summary>What does pandas pivot do, and how can it help align features and labels?</summary>

  **`pivot(index, columns, values)`** reshapes long → wide and sorts by index — exploit that for aligning X with y, and verify with an `assert`.

  </details>
* <details>
  <summary>How does integer-array indexing differ between DataFrames and NumPy arrays?</summary>

  **DataFrame vs. ndarray indexing:** `X[train]` with an integer array works on NumPy arrays but not DataFrames (integers = column labels). Use `.to_numpy()` or `.iloc[train]`.

  </details>
* <details>
  <summary>How does pandas concat affect later mutations of its input frames?</summary>

  **`concat` copies data:** mutating the input frames *after* `pd.concat` does not affect the result — add label columns *before* concatenating.

  </details>
* <details>
  <summary>How do you sort a DataFrame by a column, and what does where do?</summary>

  **Method names:** it's `sort_values('col')`, not `sort()`; `.where(cond, other)` keeps values where cond is True and replaces where False.

  </details>

## Algorithms

### BFS and graph traversal

* <details>
  <summary>How can BFS traverse a binary tree both upward and downward?</summary>

  **Tree as graph:** Add a parent map to treat a binary tree as an undirected graph, then use BFS with a visited set to traverse by distance.

  </details>
* <details>
  <summary>How does multi-source BFS find the shortest path from any of several sources?</summary>

  **Multi-source BFS:** Initialize a single queue with all source nodes at distance `0`; BFS then finds the shortest path from any source.

  </details>
* <details>
  <summary>How can connected-component labeling distinguish a starting island from a destination island?</summary>

  **Connected-component labeling:** Mark all nodes of the first component before BFS so its cells can be distinguished from the target component.

  </details>

* <details>
  <summary>Why does BFS find shortest paths in an unweighted graph?</summary>

  **Shortest paths:** BFS explores vertices in nondecreasing distance from the source; in an unweighted graph, the first discovered target has minimum path length.

  </details>
* <details>
  <summary>How should a complete BFS state be placed in the queue?</summary>

  **Queue states:** Enqueue each complete state as one item, e.g., `(node, distance)`, rather than separate components.

  </details>
* <details>
  <summary>What information should a BFS state include?</summary>

  **State design:** Include everything that affects future moves, not just location, so the same location can be revisited with different capabilities.

  </details>
* <details>
  <summary>When should BFS mark a vertex visited, and why?</summary>

  **Visited timing:** Mark a vertex visited when enqueueing it to avoid duplicate queue entries and redundant exploration.

  </details>
* <details>
  <summary>How should goal conditions be defined for a traversal?</summary>

  **Goal conditions:** Define precisely when a goal is reached, including exclusions, and distinguish reaching the goal from taking a step beyond it.

  </details>
* <details>
  <summary>What should a traversal&#x27;s distance counter represent?</summary>

  **Distance semantics:** Specify what one edge or step represents and update the counter consistently.

  </details>
* <details>
  <summary>What is the tradeoff of storing visited markers in the input?</summary>

  **In-place visitation:** Reusing input storage for visited markers saves a separate visited structure but mutates the input.

  </details>
* <details>
  <summary>What are the time and space complexities of BFS?</summary>

  **Complexity:** BFS takes `O(V + E)` time and `O(V)` auxiliary space when each vertex is enqueued once with adjacency-list representation.

  </details>
* <details>
  <summary>Which edge cases should graph traversal tests cover?</summary>

  **Edge cases:** Test empty inputs, unreachable goals, source equal to goal, boundary conditions, and multiple targets.

  </details>

### Python

* <details>
  <summary>How can bounds checks and short-circuiting make indexing safe?</summary>

  **Safe indexing:** Check bounds before indexing; short-circuit Boolean operators can guard potentially invalid accesses.

  </details>
* <details>
  <summary>When does an inner Python function need nonlocal?</summary>

  **Python closure scope:** Inner functions can read enclosing bindings; `nonlocal` is needed when rebinding a variable from an enclosing function scope.

  </details>
