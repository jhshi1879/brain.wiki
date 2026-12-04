# Brain

## Contents

- [ML](#ml)
  - [K-Means](#k-means)
    - [K-means quick review](#k-means-quick-review)
    - [Objective](#objective)
    - [Lloyd's algorithm](#lloyds-algorithm)
    - [Image color quantization](#image-color-quantization)
    - [Initialization and convergence](#initialization-and-convergence)
    - [Cost and limitations](#cost-and-limitations)
  - [NumPy](#numpy)
    - [Facts](#facts)
      - [Masked division and copying](#masked-division-and-copying)

## ML

### K-Means

#### K-means quick review

- **Goal:** partition data into $K$ clusters by minimizing within-cluster squared distance.
- **Assignment:** give each point to its nearest centroid.
- **Update:** move each centroid to the mean of its assigned points.
- **Convergence:** each assignment/update iteration does not increase the objective, but the result may be a local minimum.
- **Color quantization:** treat each pixel as a color vector and replace it with its cluster's centroid color.

#### Objective

K-means minimizes the within-cluster sum of squared Euclidean distances:

$\displaystyle J = \sum_{i=1}^{N} \left\|x_i - \mu_{z_i}\right\|_2^2$

Here, $x_i$ is a data point, $z_i$ is its cluster assignment, and $\mu_{z_i}$ is that cluster's centroid.

#### Lloyd's algorithm

1. Initialize $K$ centroids.
2. **Assignment step:** assign each point to its nearest centroid, $z_i = \arg\min_{k \in \{1,\ldots,K\}} \|x_i-\mu_k\|_2^2$.
3. **Update step:** replace each centroid with the mean of its assigned points, $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k}x_i$.
4. Repeat until assignments stop changing, centroid movement is small, or an iteration limit is reached.

#### Image color quantization

- Represent an RGB pixel as a feature vector $x_i = [R_i,G_i,B_i]$.
- The $K$ centroids represent a reduced color palette.
- Replace every pixel with the color of its assigned centroid.
- Smaller $K$ generally gives a smaller palette but more color distortion.

#### Initialization and convergence

- Different initial centroids can lead to different local minima; multiple restarts can help find a lower objective.
- The objective is non-increasing across iterations, and assignments come from a finite set, so Lloyd's algorithm eventually stabilizes (subject to tie-handling details).
- An empty cluster has no points to average. An implementation needs a policy for reinitializing or otherwise handling its centroid.

#### Cost and limitations

- A typical iteration costs about $O(NKD)$ for $N$ points, $K$ clusters, and $D$ features.
- $K$ must be chosen in advance.
- Distance depends on feature scaling; features with larger numeric ranges can dominate.
- K-means is sensitive to outliers and works best when clusters are compact under the chosen distance.
- Euclidean distance in RGB is convenient, but does not perfectly model perceptual color differences.

### NumPy

<a name="numpy-facts"></a>

#### Facts

- Broadcasting compares dimensions from right to left: dimensions are compatible if they are equal or one is `1`. A size-1 dimension expands to match the other.
- Arithmetic on fixed-width integer arrays, such as `uint8` or `int32`, can overflow or wrap when results exceed the dtype's range. Convert operands to a sufficiently wide signed or floating-point dtype before arithmetic when needed; converting afterward cannot recover an already-overflowed result.
- With a single integer-array index, its position in the brackets determines the axis it indexes: `a[idx]` indexes axis 0, while `a[:, idx]` indexes axis 1. The index array's shape replaces that axis in the result, and unindexed axes remain in order.
- For example, if `a` has shape `(K, C)` and `idx` has shape `(H, W)`, then `a[idx]` has shape `(H, W, C)`.

##### Masked division and copying

- `np.divide(a, b, where=mask, out=result)` writes division results where the broadcast mask is true. Where it is false, existing values in `result` remain unchanged; there is no separate `else` argument.
- Initialize the output with the desired fallback values before masked division. `np.empty` leaves entries uninitialized, so it cannot by itself preserve previous values at masked positions.
- The output must match the broadcast result shape and support the division's dtype. Integer output arrays generally cannot hold true-division results under NumPy's default casting rules.
- Numeric NumPy arrays use `.copy()`, not `.deepcopy()`. A normal array copy provides independent numeric storage; recursive deep copying is unnecessary.
- `.copy()` preserves the original array's `dtype`: a copy of an integer array remains integer and does not automatically become floating-point. Use `.astype()` when a type conversion is needed.
- Copying an array of shape `(K, C)` costs O(KC) time and O(KC) storage. `np.empty` avoids initializing elements, but allocation is not guaranteed to be constant-time. Compare copying with the dominant operation: processing an `(H, W, C, K)` array touches O(HWCK) elements.
