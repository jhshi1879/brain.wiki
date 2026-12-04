# Brain

## 目录

- [机器学习](#ml)
  - [K-Means](#k-means)
    - [K-means 快速回顾](#k-means-quick-review)
    - [目标函数](#objective)
    - [Lloyd 算法](#lloyds-algorithm)
    - [图像颜色量化](#image-color-quantization)
    - [初始化与收敛](#initialization-and-convergence)
    - [计算成本与局限性](#cost-and-limitations)
  - [NumPy](#numpy)
    - [知识点](#facts)
      - [掩码除法与复制](#masked-division-and-copying)

<a name="ml"></a>
## 机器学习

### K-Means

<a name="k-means-quick-review"></a>
#### K-means 快速回顾

- **目标：**通过最小化簇内平方距离，将数据划分为 $K$ 个簇。
- **分配：**将每个点分配给最近的质心。
- **更新：**将每个质心移至分配给它的点的均值。
- **收敛：**每次分配和更新迭代都不会增大目标函数值，但结果可能是局部最小值。
- **颜色量化：**将每个像素视为一个颜色向量，并用其所属簇的质心颜色替换它。

<a name="objective"></a>
#### 目标函数

K-means 最小化簇内欧氏距离的平方和：

$\displaystyle J = \sum_{i=1}^{N} \left\|x_i - \mu_{z_i}\right\|_2^2$

其中，$x_i$ 是数据点，$z_i$ 是它所属的簇，$\mu_{z_i}$ 是该簇的质心。

<a name="lloyds-algorithm"></a>
#### Lloyd 算法

1. 初始化 $K$ 个质心。
2. **分配步骤：**将每个点分配给最近的质心，$z_i = \arg\min_{k \in \{1,\ldots,K\}} \|x_i-\mu_k\|_2^2$。
3. **更新步骤：**用分配给每个质心的点的均值替换该质心，$\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k}x_i$。
4. 重复以上步骤，直到分配不再变化、质心移动很小，或达到迭代次数上限。

<a name="image-color-quantization"></a>
#### 图像颜色量化

- 将 RGB 像素表示为特征向量 $x_i = [R_i,G_i,B_i]$。
- $K$ 个质心构成一个缩减后的调色板。
- 将每个像素替换为其所属质心的颜色。
- 较小的 $K$ 通常会缩小调色板，但会增加颜色失真。

<a name="initialization-and-convergence"></a>
#### 初始化与收敛

- 不同的初始质心可能导致不同的局部最小值；多次重新初始化有助于找到更低的目标函数值。
- 每次迭代的目标函数值不增，且可能的分配方式有限，因此 Lloyd 算法最终会稳定（具体取决于距离相等时的处理方式）。
- 空簇没有可用于求均值的点。实现时需要制定重新初始化或以其他方式处理其质心的策略。

<a name="cost-and-limitations"></a>
#### 计算成本与局限性

- 对于 $N$ 个点、$K$ 个簇和 $D$ 个特征，一次典型迭代的计算成本约为 $O(NKD)$。
- 必须提前选择 $K$。
- 距离取决于特征缩放；数值范围较大的特征可能占主导地位。
- K-means 对异常值敏感，在所选距离度量下簇较紧凑时效果最好。
- RGB 空间中的欧氏距离使用方便，但不能完全反映人眼对颜色差异的感知。

### NumPy

<a name="numpy-facts"></a>
<a name="facts"></a>
#### 知识点

- 使用单个整数数组索引时，它在方括号中的位置决定所索引的轴：`a[idx]` 索引第 0 轴，`a[:, idx]` 索引第 1 轴。结果中该轴由索引数组的形状替代，未被索引的轴保持原有顺序。
- 例如，如果 `a` 的形状为 `(K, C)`，`idx` 的形状为 `(H, W)`，则 `a[idx]` 的形状为 `(H, W, C)`。

<a name="masked-division-and-copying"></a>
##### 掩码除法与复制

- `np.divide(a, b, where=mask, out=result)` 在广播后的掩码为真的位置写入除法结果；掩码为假的位置保留 `result` 中原有的值，没有单独的 `else` 参数。
- 在掩码除法之前，用所需的默认值初始化输出。`np.empty` 不初始化元素，因此不能单独用于保留掩码位置的原有值。
- 输出必须匹配广播结果的形状，并支持除法结果的数据类型。在 NumPy 默认的类型转换规则下，整数输出数组通常不能保存真除法的结果。
- 数值型 NumPy 数组使用 `.copy()`，而不是 `.deepcopy()`。普通数组复制会提供独立的数值存储，无需递归深拷贝。
- `.copy()` 保留原数组的 `dtype`：整数数组的副本仍为整数类型，不会自动变成浮点数。需要转换类型时，可使用 `.astype()`。
- 复制形状为 `(K, C)` 的数组需要 O(KC) 时间和 O(KC) 存储空间。`np.empty` 避免初始化元素，但内存分配不保证是常数时间。应将复制成本与主要操作比较：处理 `(H, W, C, K)` 数组需要访问 O(HWCK) 个元素。
