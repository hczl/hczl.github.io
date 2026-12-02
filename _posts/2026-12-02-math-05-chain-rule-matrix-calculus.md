---
title: "大模型的数学基础（五）：链式法则与矩阵求导"
description: "从一元复合函数与分叉路径的局部线性近似出发，推导出雅可比矩阵、反向传播的加括号顺序与矩阵乘法的梯度传递公式，并手算一个两层网络的完整前向与反向过程。"
date: 2026-12-02 17:11:00 +0800
tags: [数学, 微积分, 线性代数]
math: true
series: math
series_order: 5
---

上一篇讨论的导数、偏导数与梯度，处理的都是单个函数直接对它的输入求导。真实神经网络由几十个线性变换和非线性激活层首尾相接叠成：输入 $$X$$ 先乘第一层权重 $$W_1$$，过一次激活函数得到中间结果，再乘第二层权重 $$W_2$$，如此传递几十层后才算出最终的标量损失 $$\mathcal{L}$$。如果试图把所有层展开成一个巨型公式再对第一层参数求偏导，表达式会膨胀到无法书写；而且每一层的参数本身都是矩阵，需要在不把矩阵拆成几千万个独立标量方程的前提下，直接用矩阵乘法把梯度一层层传回来。

解决这两个问题的核心工具是微积分里的链式法则（Chain Rule）及其在向量与矩阵上的推广。文中验证代码在 Python 3.9.6、NumPy 2.0.2 下运行。

## 一元链式法则与多路径汇合

先从最简单的单变量两步接力看起。设自变量 $$x$$ 先算出中间变量 $$u = g(x) = 3x + 1$$，再由 $$u$$ 算出输出 $$y = f(u) = u^2$$。取基准点 $$x = 1$$，此时中间变量为 $$u = 3 \times 1 + 1 = 4$$，最终输出为 $$y = 4^2 = 16$$。在 $$x = 1$$ 处，第一段导数 $$g'(x) = 3$$ 取值为 $$g'(1) = 3$$，第二段导数 $$f'(u) = 2u$$ 在 $$u = 4$$ 处取值为 $$f'(4) = 2 \times 4 = 8$$。

现在问：把 $$x$$ 从 $$1$$ 微调一个很小的量 $$\Delta x$$，最终输出 $$y$$ 大约变化多少？连续套用两次上一篇的[一元一阶线性近似](/notes/math-04-derivatives-gradients/#eq-linear-approx-1d)：

1. 第一步 $$x$$ 变动 $$\Delta x$$，引起中间变量 $$u$$ 变动 $$\Delta u \approx g'(x)\,\Delta x$$（在 $$x = 1$$ 处即 $$\Delta u \approx 3\,\Delta x$$）；
2. 第二步把 $$\Delta u$$ 当作 $$f(u)$$ 的输入微调量，引起 $$y$$ 变动 $$\Delta y \approx f'(u)\,\Delta u$$。把上一步的 $$\Delta u$$ 代入，得到 $$\Delta y \approx f'(u)\,g'(x)\,\Delta x$$（在 $$x = 1$$ 处即 $$\Delta y \approx 8 \times 3\,\Delta x = 24\,\Delta x$$）。

两边同除以 $$\Delta x$$ 并令 $$\Delta x \to 0$$（高阶余项在极限下消失），就得到复合函数求导的一元链式法则：

$$
\frac{\mathrm{d}y}{\mathrm{d}x} = \frac{\mathrm{d}y}{\mathrm{d}u}\frac{\mathrm{d}u}{\mathrm{d}x} = f'\bigl(g(x)\bigr)\,g'(x)
$$
{: #eq-chain-1d }

直观上，导数是局部放大倍数：第一步放大 $$3$$ 倍，第二步再放大 $$8$$ 倍，两步串联在一起的总放大倍数就是两者相乘 $$8 \times 3 = 24$$。把 $$y = (3x + 1)^2 = 9x^2 + 6x + 1$$ 直接展开求导得 $$18x + 6$$，代入 $$x = 1$$ 同样等于 $$24$$。

实际网络里的计算往往不是单线串联，同一个变量经常分叉送往两条或更多路径，最后再汇合到损失函数（把变量和算子按依赖关系画成的有向图称为计算图，Computation Graph）。例如设 $$u_1 = 2x$$、$$u_2 = x + 3$$，两者相乘得到标量 $$\mathcal{L}(u_1, u_2) = u_1 u_2$$。在 $$x = 1$$ 处，$$u_1 = 2$$、$$u_2 = 4$$、$$\mathcal{L} = 8$$。

当 $$x$$ 发生微小变动 $$\Delta x$$ 时，两条分支会同时跟着变动：$$\Delta u_1 \approx \dfrac{\partial u_1}{\partial x}\Delta x$$，$$\Delta u_2 \approx \dfrac{\partial u_2}{\partial x}\Delta x$$。站在汇合点 $$\mathcal{L}(u_1, u_2)$$ 看，两个输入同时发生了微小位移，按上一篇的[多元一阶线性近似](/notes/math-04-derivatives-gradients/#eq-linear-approx-nd)，总变化量等于各路引起的变化量之和：

$$
\Delta \mathcal{L} \approx \frac{\partial \mathcal{L}}{\partial u_1}\Delta u_1 + \frac{\partial \mathcal{L}}{\partial u_2}\Delta u_2 \approx \left(\frac{\partial \mathcal{L}}{\partial u_1}\frac{\partial u_1}{\partial x} + \frac{\partial \mathcal{L}}{\partial u_2}\frac{\partial u_2}{\partial x}\right)\Delta x
$$

两边同除以 $$\Delta x$$ 并取极限，推广到 $$m$$ 条并联路径（即 $$x$$ 通过 $$u_1, u_2, \dots, u_m$$ 影响 $$\mathcal{L}$$），就得到多路径链式法则：

$$
\frac{\partial \mathcal{L}}{\partial x} = \sum_{k=1}^{m} \frac{\partial \mathcal{L}}{\partial u_k}\frac{\partial u_k}{\partial x}
$$
{: #eq-chain-multi }

口诀可以记成八个字：<span id="ref-series-parallel">同一条路径上串联相乘，不同路径在分叉点汇合时并联相加。</span>拿刚才的 $$\mathcal{L} = u_1 u_2$$（$$u_1 = 2x,\; u_2 = x + 3$$）在 $$x = 1$$ 处核对：第一条路径的偏导乘积是 $$\dfrac{\partial \mathcal{L}}{\partial u_1}\dfrac{\partial u_1}{\partial x} = u_2 \times 2 = 4 \times 2 = 8$$；第二条路径的偏导乘积是 $$\dfrac{\partial \mathcal{L}}{\partial u_2}\dfrac{\partial u_2}{\partial x} = u_1 \times 1 = 2 \times 1 = 2$$；两路相加得 $$8 + 2 = 10$$。直接把 $$\mathcal{L} = 2x(x + 3) = 2x^2 + 6x$$ 展开求导得 $$4x + 6$$，代入 $$x = 1$$ 同样是 $$10$$。

## 雅可比矩阵与向量链式法则

神经网络的中间层接收一个向量 $$\mathbf{x} \in \mathbb{R}^n$$，输出的也是一个向量 $$\mathbf{z} = \mathbf{g}(\mathbf{x}) \in \mathbb{R}^m$$。上一篇处理标量输出时，$$n$$ 个偏导数刚好排成一个列向量（梯度）；现在输出有 $$m$$ 个分量 $$z_1, \dots, z_m$$，每个输出分量都能对 $$n$$ 个输入分量 $$x_1, \dots, x_n$$ 求偏导，一共产生 $$m \times n$$ 个偏导数。

这 $$m \times n$$ 个数该按什么行列顺序摆放？回到一阶线性近似：当输入向量发生微小位移 $$\Delta \mathbf{x} = [\Delta x_1, \dots, \Delta x_n]^\top$$ 时，第 $$i$$ 个输出分量 $$z_i$$ 的变化量为

$$
\Delta z_i \approx \sum_{j=1}^{n} \frac{\partial z_i}{\partial x_j}\Delta x_j \qquad (i = 1, \dots, m)
$$

对照第一篇矩阵乘向量的[按行点积读法](/notes/math-01-vectors-matrices/#eq-matvec-rows)，要想把上面 $$m$$ 个等式合写成 $$\Delta \mathbf{z} \approx J\,\Delta \mathbf{x}$$，矩阵 $$J$$ 的第 $$i$$ 行第 $$j$$ 列就必须放 $$\partial z_i / \partial x_j$$。这张 $$m \times n$$ 的偏导矩阵称为向量函数 $$\mathbf{z} = \mathbf{g}(\mathbf{x})$$ 的雅可比矩阵（Jacobian Matrix），记作 $$J$$ 或 $$\dfrac{\partial \mathbf{z}}{\partial \mathbf{x}}$$：

$$
J = \frac{\partial \mathbf{z}}{\partial \mathbf{x}} = \begin{bmatrix}
\dfrac{\partial z_1}{\partial x_1} & \cdots & \dfrac{\partial z_1}{\partial x_n} \\[6pt]
\vdots & \ddots & \vdots \\[6pt]
\dfrac{\partial z_m}{\partial x_1} & \cdots & \dfrac{\partial z_m}{\partial x_n}
\end{bmatrix} \in \mathbb{R}^{m \times n}, \qquad \Delta \mathbf{z} \approx J\,\Delta \mathbf{x}
$$
{: #eq-jacobian-def }

雅可比矩阵的行数等于输出维数 $$m$$，列数等于输入维数 $$n$$，因此 $$J\,\Delta \mathbf{x}$$ 的形状是 $$(m \times n)(n \times 1) = m \times 1$$，与 $$\Delta \mathbf{z}$$ 一致。先算出神经网络里最常用的两个基础模块的雅可比矩阵：

1. 线性变换 $$\mathbf{z} = A\mathbf{x}$$（其中 $$A \in \mathbb{R}^{m \times n}$$）：第 $$i$$ 个输出分量为 $$z_i = \sum_{k=1}^n A_{ik} x_k$$。对固定的 $$x_j$$ 求偏导时，求和号里只有 $$k = j$$ 那一项含 $$x_j$$，导数为 $$A_{ij}$$，即 $$J_{ij} = A_{ij}$$。因此线性变换 $$A\mathbf{x}$$ 的雅可比矩阵就是矩阵 $$A$$ 本身。
2. 逐元素激活函数 $$\mathbf{h} = \phi(\mathbf{z})$$（其中 $$\mathbf{z}, \mathbf{h} \in \mathbb{R}^m$$，第 $$i$$ 个分量为 $$h_i = \phi(z_i)$$）：因为 $$h_i$$ 只依赖同位置的 $$z_i$$，与其余分量 $$z_j$$（$$j \ne i$$）无关，所以非对角线上的偏导 $$\partial h_i / \partial z_j = 0$$，对角线上的偏导 $$\partial h_i / \partial z_i = \phi'(z_i)$$。它的雅可比矩阵是一张 $$m \times m$$ 的对角矩阵 $$\mathrm{diag}\bigl(\phi'(z_1), \dots, \phi'(z_m)\bigr)$$。

现在把中间向量层接进损失函数：设 $$\mathbf{x} \in \mathbb{R}^n$$ 算出 $$\mathbf{z} = \mathbf{g}(\mathbf{x}) \in \mathbb{R}^m$$，后续网络再由 $$\mathbf{z}$$ 算出最终标量损失 $$\mathcal{L}$$。假设反向传播已经算出了 $$\mathcal{L}$$ 对 $$\mathbf{z}$$ 的梯度列向量 $$\nabla_{\mathbf{z}} \mathcal{L} \in \mathbb{R}^m$$（第 $$i$$ 个分量为 $$\partial \mathcal{L} / \partial z_i$$），怎样求 $$\mathcal{L}$$ 对前一层输入 $$\mathbf{x}$$ 的梯度 $$\nabla_{\mathbf{x}} \mathcal{L} \in \mathbb{R}^n$$？

对任意固定的输入下标 $$j \in \{1, \dots, n\}$$，$$x_j$$ 会同时影响 $$z_1, \dots, z_m$$ 共 $$m$$ 个中间分量，再汇合到 $$\mathcal{L}$$。套用多路径链式法则[式](#eq-chain-multi)，并代入雅可比矩阵定义 $$J_{ij} = \partial z_i / \partial x_j$$ 以及转置关系 $$J_{ij} = (J^\top)_{ji}$$：

$$
\frac{\partial \mathcal{L}}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial z_i}\frac{\partial z_i}{\partial x_j} = \sum_{i=1}^{m} J_{ij}\,\frac{\partial \mathcal{L}}{\partial z_i} = \sum_{i=1}^{m} (J^\top)_{ji}\,(\nabla_{\mathbf{z}} \mathcal{L})_i = \bigl(J^\top \nabla_{\mathbf{z}} \mathcal{L}\bigr)_j
$$

把 $$j = 1, \dots, n$$ 按列排起来，就得到向量梯度的链式法则：

$$
\nabla_{\mathbf{x}} \mathcal{L} = \left(\frac{\partial \mathbf{z}}{\partial \mathbf{x}}\right)^\top \nabla_{\mathbf{z}} \mathcal{L} = J^\top \nabla_{\mathbf{z}} \mathcal{L}
$$
{: #eq-vec-chain }

这里为什么会多出一个转置 $$J^\top$$？从矩阵乘法的形状就能核对：$$J$$ 是 $$m \times n$$，上游传回来的梯度列向量 $$\nabla_{\mathbf{z}} \mathcal{L}$$ 是 $$m \times 1$$，只有把 $$J$$ 转置成 $$n \times m$$，左乘 $$(n \times m)(m \times 1)$$ 才能消掉中间的 $$m$$，得到与 $$\mathbf{x}$$ 同形状的 $$n \times 1$$ 列向量。

把前面两个基础模块的 $$J$$ 代入[式](#eq-vec-chain)，立即得到它们的梯度反传规则：

- 穿过线性变换 $$\mathbf{z} = A\mathbf{x}$$（$$J = A$$）：$$\nabla_{\mathbf{x}} \mathcal{L} = A^\top \nabla_{\mathbf{z}} \mathcal{L}$$。
- 穿过逐元素激活 $$\mathbf{h} = \phi(\mathbf{z})$$（$$J = \mathrm{diag}(\phi'(\mathbf{z}))$$，对角矩阵转置不变）：对角矩阵乘列向量等于对应位置元素直接相乘，即 $$\nabla_{\mathbf{z}} \mathcal{L} = \phi'(\mathbf{z}) \odot \nabla_{\mathbf{h}} \mathcal{L}$$，其中符号 $$\odot$$ 表示两个同形状向量（或矩阵）按对应位置逐元素相乘（也称 Hadamard 乘积）。

下面拿一个 $$2$$ 维输入变 $$3$$ 维、过一次上一篇介绍的 SiLU 激活（[导数公式](/notes/math-04-derivatives-gradients/#eq-silu-deriv)）、再算平方误差 $$\mathcal{L} = \tfrac{1}{2}\lVert \mathbf{h} - \mathbf{t} \rVert_2^2$$ 的例子，用代码对照[式](#eq-vec-chain)与上一篇的[中心差分](/notes/math-04-derivatives-gradients/#eq-cen-diff)：

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def silu(z):
    return z * sigmoid(z)

def silu_prime(z):
    s = sigmoid(z)
    return s + z * s * (1.0 - s)

A = np.array([[ 2.0, -1.0],
              [ 1.0,  0.5],
              [-1.0,  2.0]])
x = np.array([1.0, 2.0])
t = np.array([1.0, 2.0, 1.0])

def loss(v):
    h = silu(A @ v)
    return 0.5 * float(np.sum((h - t) ** 2))

z = A @ x
h = silu(z)
g_h = h - t                         # L = 0.5 * ||h - t||^2 对 h 的梯度
g_z = silu_prime(z) * g_h           # 穿过逐元素 SiLU：对应位置相乘
g_x = A.T @ g_z                     # 穿过 z = Ax：左乘 Aᵀ

eps = 1e-6
num_gx = np.array([(loss(x + eps * e) - loss(x - eps * e)) / (2 * eps)
                   for e in np.eye(2)])
print("backprop grad_x:", g_x.round(6))
print("central  grad_x:", num_gx.round(6))
print("L2 diff:        ", f"{np.linalg.norm(g_x - num_gx):.2e}")
```

```text
backprop grad_x: [-3.281445  4.412766]
central  grad_x: [-3.281445  4.412766]
L2 diff:         2.36e-10
```

## 前向模式与反向传播：括号往哪边加

把[式](#eq-vec-chain)往多层网络推广，就会碰到一个决定深度学习能否训练的关键算力问题。设三步变换依次为 $$\mathbf{x} \in \mathbb{R}^n \to \mathbf{h}_1 \in \mathbb{R}^m \to \mathbf{h}_2 \in \mathbb{R}^k \to \mathcal{L} \in \mathbb{R}$$，前两步的雅可比矩阵分别为 $$J_1 \in \mathbb{R}^{m \times n}$$ 和 $$J_2 \in \mathbb{R}^{k \times m}$$，最后一步标量损失对 $$\mathbf{h}_2$$ 的梯度为列向量 $$\mathbf{g}_2 = \nabla_{\mathbf{h}_2} \mathcal{L} \in \mathbb{R}^k$$。连用两次[式](#eq-vec-chain)可得

$$
\nabla_{\mathbf{x}} \mathcal{L} = J_1^\top J_2^\top \mathbf{g}_2
$$
{: #eq-multi-layer-chain }

按第一篇的[矩阵乘法结合律](/notes/math-01-vectors-matrices/#ref-matmul-assoc)，三个项相乘不管先算哪一对，数学结果完全相同，但计算开销相差悬殊：

1. 如果顺着输入到输出的方向，先算左边的矩阵乘矩阵 $$(J_1^\top J_2^\top)$$（等价于先算复合雅可比 $$J_2 J_1 \in \mathbb{R}^{k \times n}$$，对应自动微分里的前向模式，Forward-Mode Automatic Differentiation），这一步需要做 $$n \times m \times k$$ 次标量乘法。当网络隐藏层维度 $$n = m = k = 4096$$ 时，仅两层雅可比相乘就要 $$4096^3 \approx 6.87 \times 10^{10}$$ 次乘法。
2. 如果从最右边的标量损失出发往回算，把括号加在右边写作 $$J_1^\top \bigl(J_2^\top \mathbf{g}_2\bigr)$$，这就是反向传播（Backpropagation，对应反向模式自动微分）：第一步算 $$\mathbf{g}_1 = J_2^\top \mathbf{g}_2$$，是 $$(m \times k)$$ 矩阵乘 $$(k \times 1)$$ 列向量，结果仍是 $$m \times 1$$ 列向量，只需 $$mk$$ 次乘法；第二步算 $$\nabla_{\mathbf{x}} \mathcal{L} = J_1^\top \mathbf{g}_1$$，又是矩阵乘列向量，只需 $$nm$$ 次乘法。同样取 $$4096$$ 维，两步合计仅需 $$2 \times 4096^2 \approx 3.36 \times 10^7$$ 次乘法，比前向乘矩阵少算 $$2048$$ 倍；遇到逐元素激活层时，连对角雅可比矩阵都不必显式构造，直接做 $$4096$$ 次逐元素乘法即可。

根本原因在于神经网络的损失函数 $$\mathcal{L}$$ 是一个 $$1$$ 维标量，而参数有成百上千亿维。从标量这一端加括号往回乘，每一步的中间结果始终保持为向量（或与该层激活同形状的张量），永远不会膨胀成层间全连接的大雅可比矩阵。

这里还要区分纸面推导记号与训练框架的实际执行：写 $$\mathbf{g}_1 = J_2^\top \mathbf{g}_2$$ 只是为了表达数学等价关系，计算图在显存里从来不会把各层的雅可比矩阵 $$J_l$$ 真正构造出来，每个底层算子编写的都是直接算出乘积 $$J_l^\top \mathbf{v}$$ 的化简公式（称为向量与雅可比乘积，Vector-Jacobian Product，简称 VJP）。反过来，如果真想从计算图里取出某一段 $$m$$ 维输出对 $$n$$ 维输入的完整雅可比矩阵 $$J \in \mathbb{R}^{m \times n}$$，由于单次反向传播只能算出 $$J^\top \mathbf{v}$$，就必须依次传入标准基向量 $$\mathbf{e}_1, \dots, \mathbf{e}_m$$ 循环跑 $$m$$ 次反向传播才能逐行抽出整张 $$J$$。大模型训练之所以跑一次反向传播就能拿齐所有参数的梯度，正是因为最终损失 $$\mathcal{L}$$ 只有 $$m = 1$$ 维。

{% include figure.html src="/assets/images/math-05-chain-rule-matrix-calculus/01-chain-rule-paths.svg" alt="左图展示分叉路径前向分开计算、反向梯度相加汇合，右图对比前向先乘雅可比矩阵与反向从标量损失逐层乘向量的计算量差异" caption="图 1：左图为多路径分叉与汇合的求导规则；右图为多层复合求导时反向加括号省去矩阵乘矩阵的原理" %}

## 矩阵对矩阵传梯度：线性层的完整公式

在第一篇的[行向量批次写法](/notes/math-01-vectors-matrices/#eq-batch-xw)里，真实代码每次处理的是一整批 $$T$$ 个 token 排成的输入矩阵 $$X \in \mathbb{R}^{T \times d_{\text{in}}}$$，右乘权重矩阵 $$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$ 得到输出矩阵

$$
Y = XW \in \mathbb{R}^{T \times d_{\text{out}}}
$$
{: #eq-linear-layer }

假设反向传播已经从后面的层传回了损失 $$\mathcal{L}$$ 对 $$Y$$ 的梯度矩阵 $$G_Y = \nabla_Y \mathcal{L} \in \mathbb{R}^{T \times d_{\text{out}}}$$（回顾上一篇定义：第 $$t$$ 行第 $$q$$ 列元素就是 $$(G_Y)_{tq} = \partial \mathcal{L} / \partial Y_{tq}$$，形状与 $$Y$$ 完全相同）。现在需要求出两个梯度矩阵：一是用来更新本层权重的 $$\nabla_W \mathcal{L} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$，二是继续传给前一层的 $$\nabla_X \mathcal{L} \in \mathbb{R}^{T \times d_{\text{in}}}$$。

如果试图定义“矩阵 $$Y$$ 对矩阵 $$W$$ 的雅可比”，那会是一个四维数组（含 $$T \times d_{\text{out}} \times d_{\text{in}} \times d_{\text{out}}$$ 个元素），既没法直接写矩阵乘法，显存也装不下。最稳妥的办法是回到第一篇的[矩阵乘法元素通项公式](/notes/math-01-vectors-matrices/#eq-matmul-elem)，写出 $$Y$$ 中第 $$t$$ 行第 $$q$$ 列元素的表达式：

$$
Y_{tq} = \sum_{p=1}^{d_{\text{in}}} X_{tp} W_{pq} \qquad (t = 1, \dots, T;\; q = 1, \dots, d_{\text{out}})
$$
{: #eq-y-elem }

接下来对单个元素套用多路径链式法则[式](#eq-chain-multi)，再把结果收回矩阵乘法：

1. 求权重梯度 $$\nabla_W \mathcal{L}$$ 的第 $$(i, j)$$ 个元素 $$\dfrac{\partial \mathcal{L}}{\partial W_{ij}}$$（固定 $$i \in \{1, \dots, d_{\text{in}}\}$$，$$j \in \{1, \dots, d_{\text{out}}\}$$）。先看[式](#eq-y-elem)里整张输出矩阵 $$Y$$ 有哪些位置用到了 $$W_{ij}$$：只有列号 $$q = j$$ 且求和下标 $$p = i$$ 时才会出现 $$W_{ij}$$。也就是说，$$W_{ij}$$ 不会影响别的列，但会同时进入第 $$j$$ 列的全部 $$T$$ 个样本输出 $$Y_{1j}, Y_{2j}, \dots, Y_{Tj}$$，在 $$Y_{tj}$$ 中的乘数系数为 $$\dfrac{\partial Y_{tj}}{\partial W_{ij}} = X_{ti}$$。

   把这 $$T$$ 条路径的贡献按[式](#eq-chain-multi)加起来，再利用转置定义 $$X_{ti} = (X^\top)_{it}$$：

   $$
   \frac{\partial \mathcal{L}}{\partial W_{ij}} = \sum_{t=1}^{T} \frac{\partial \mathcal{L}}{\partial Y_{tj}}\frac{\partial Y_{tj}}{\partial W_{ij}} = \sum_{t=1}^{T} (G_Y)_{tj}\,X_{ti} = \sum_{t=1}^{T} (X^\top)_{it}\,(G_Y)_{tj} = (X^\top G_Y)_{ij}
   $$

   最右边正好是矩阵乘积 $$X^\top G_Y$$ 的第 $$(i, j)$$ 个元素。把所有位置拼回整张矩阵，得到权重梯度公式：

   $$
   \nabla_W \mathcal{L} = X^\top G_Y \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}
   $$
   {: #eq-grad-w }

   如果按第一篇的[外积之和读法](/notes/math-01-vectors-matrices/#eq-matmul-outer)看 $$X^\top G_Y$$，设第 $$t$$ 个样本的输入行向量转成列向量为 $$\mathbf{x}_t \in \mathbb{R}^{d_{\text{in}}}$$、对应的上游梯度列向量为 $$\mathbf{g}_{Y, t} \in \mathbb{R}^{d_{\text{out}}}$$，那么 $$X^\top G_Y = \sum_{t=1}^T \mathbf{x}_t \mathbf{g}_{Y, t}^\top$$：整批样本的总权重梯度，就是每个样本单独算出的秩 1 外积梯度直接相加。

2. 求输入梯度 $$\nabla_X \mathcal{L}$$ 的第 $$(t, i)$$ 个元素 $$\dfrac{\partial \mathcal{L}}{\partial X_{ti}}$$（固定样本行 $$t \in \{1, \dots, T\}$$ 和输入维度 $$i \in \{1, \dots, d_{\text{in}}\}$$）。再看[式](#eq-y-elem)里哪些位置用到了 $$X_{ti}$$：线性层在样本行之间互不掺杂，$$X_{ti}$$ 只出现在同一行 $$t$$ 的全部 $$d_{\text{out}}$$ 个输出元素 $$Y_{t1}, Y_{t2}, \dots, Y_{t, d_{\text{out}}}$$ 中（当求和下标 $$p = i$$ 时），在 $$Y_{tq}$$ 中的乘数系数为 $$\dfrac{\partial Y_{tq}}{\partial X_{ti}} = W_{iq}$$。

   把这 $$d_{\text{out}}$$ 条路径按[式](#eq-chain-multi)相加，并利用 $$W_{iq} = (W^\top)_{qi}$$：

   $$
   \frac{\partial \mathcal{L}}{\partial X_{ti}} = \sum_{q=1}^{d_{\text{out}}} \frac{\partial \mathcal{L}}{\partial Y_{tq}}\frac{\partial Y_{tq}}{\partial X_{ti}} = \sum_{q=1}^{d_{\text{out}}} (G_Y)_{tq}\,W_{iq} = \sum_{q=1}^{d_{\text{out}}} (G_Y)_{tq}\,(W^\top)_{qi} = (G_Y W^\top)_{ti}
   $$

   拼回整张矩阵，得到传给前一层的输入梯度公式：

   $$
   \nabla_X \mathcal{L} = G_Y W^\top \in \mathbb{R}^{T \times d_{\text{in}}}
   $$
   {: #eq-grad-x }

3. 如果线性层还带有行偏置 $$\mathbf{b} \in \mathbb{R}^{1 \times d_{\text{out}}}$$，即每个样本行都加上同一个偏置 $$Y_{tq} = (XW)_{tq} + b_q$$，那么 $$b_j$$ 会以系数 $$1$$ 进入第 $$j$$ 列的全部 $$T$$ 个样本输出 $$Y_{1j}, \dots, Y_{Tj}$$。按多路径相加，偏置梯度就是把 $$G_Y$$ 沿样本行维度直接求和：$$\dfrac{\partial \mathcal{L}}{\partial b_j} = \sum_{t=1}^T (G_Y)_{tj}$$。

推完一遍严格证明之后，日常写代码时可以用形状匹配法快速核对[式](#eq-grad-w)和[式](#eq-grad-x)里的转置位置。随便赋三个互不相等的维度，比如 $$T = 2,\; d_{\text{in}} = 3,\; d_{\text{out}} = 4$$：已知 $$X$$ 是 $$2 \times 3$$，$$W$$ 是 $$3 \times 4$$，上游梯度 $$G_Y$$ 是 $$2 \times 4$$。

- 求 $$\nabla_W \mathcal{L}$$ 时目标形状与 $$W$$ 相同，必须是 $$3 \times 4$$。手头只有 $$X$$（$$2 \times 3$$）和 $$G_Y$$（$$2 \times 4$$），要把公共维度 $$2$$ 消掉并凑出 $$3 \times 4$$，唯一合法的乘法只有 $$(3 \times 2)(2 \times 4)$$，即 $$X^\top G_Y$$。
- 求 $$\nabla_X \mathcal{L}$$ 时目标形状与 $$X$$ 相同，必须是 $$2 \times 3$$。手头只有 $$G_Y$$（$$2 \times 4$$）和 $$W$$（$$3 \times 4$$），要消掉公共维度 $$4$$ 并凑出 $$2 \times 3$$，唯一合法的乘法只有 $$(2 \times 4)(4 \times 3)$$，即 $$G_Y W^\top$$。

下面的分步演示把 $$T = 2,\; d_{\text{in}} = 3,\; d_{\text{out}} = 4$$ 的具体整数放进矩阵格子里，依次展示 $$W_{ij}$$ 与 $$X_{ti}$$ 在前向中影响哪些输出位置，以及上游梯度如何汇合并通过转置拼成矩阵乘法：

{% include matgrad-demo.html id="math05-matgrad" caption="线性层 Y = XW 的反向梯度传递：单个权重格与输入格的影响范围、多路径汇合及转置矩阵乘法" %}

## 手算两层网络的一次前向与反向

把上面推出来的几条规则串起来，拿一个包含 $$T = 2$$ 条样本、两层权重和一个 ReLU 激活的小网络从头到尾手算一遍。给定输入矩阵 $$X \in \mathbb{R}^{2 \times 2}$$、目标输出 $$Y \in \mathbb{R}^{2 \times 1}$$ 以及当前两层权重 $$W_1 \in \mathbb{R}^{2 \times 2}$$、$$W_2 \in \mathbb{R}^{2 \times 1}$$：

$$
X = \begin{bmatrix} 1 & 2 \\ 3 & -1 \end{bmatrix}, \quad
Y = \begin{bmatrix} 3 \\ 3 \end{bmatrix}, \quad
W_1 = \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}, \quad
W_2 = \begin{bmatrix} 2 \\ -1 \end{bmatrix}
$$
{: #eq-toy-net-init }

网络按顺序执行 $$Z_1 = XW_1$$、$$H = \mathrm{ReLU}(Z_1) = \max(0, Z_1)$$、$$\hat{Y} = HW_2$$，最后用平方误差 $$\mathcal{L} = \tfrac{1}{2}\lVert \hat{Y} - Y \rVert_2^2 = \tfrac{1}{2}\sum_{t=1}^2 (\hat{Y}_{t1} - Y_{t1})^2$$ 度量预测偏差。先按从左到右的顺序算出前向各层数值：

1. 第一层线性变换 $$Z_1 = XW_1$$：

   $$
   Z_1 = \begin{bmatrix} 1 & 2 \\ 3 & -1 \end{bmatrix}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 \times 1 + 2 \times 1 & 1 \times (-1) + 2 \times 1 \\ 3 \times 1 + (-1) \times 1 & 3 \times (-1) + (-1) \times 1 \end{bmatrix} = \begin{bmatrix} 3 & 1 \\ 2 & -4 \end{bmatrix}
   $$

2. 逐元素 ReLU 激活 $$H = \max(0, Z_1)$$：保留正数，仅右下角的 $$-4$$ 被置为 $$0$$，得到非对称激活矩阵

   $$
   H = \begin{bmatrix} 3 & 1 \\ 2 & 0 \end{bmatrix}
   $$

3. 第二层线性输出 $$\hat{Y} = HW_2$$ 与标量损失 $$\mathcal{L}$$：

   $$
   \hat{Y} = \begin{bmatrix} 3 & 1 \\ 2 & 0 \end{bmatrix}\begin{bmatrix} 2 \\ -1 \end{bmatrix} = \begin{bmatrix} 6 - 1 \\ 4 - 0 \end{bmatrix} = \begin{bmatrix} 5 \\ 4 \end{bmatrix}, \qquad
   \mathcal{L} = \frac{1}{2}\bigl((5 - 3)^2 + (4 - 3)^2\bigr) = \frac{1}{2}(4 + 1) = 2.5
   $$

前向算完后，需要保留 $$X$$、$$Z_1$$ 和 $$H$$ 供反向求导使用。现在从最右端的 $$\mathcal{L} = 2.5$$ 出发，逐步往左反传梯度：

1. 损失对预测值 $$\hat{Y}$$ 的梯度 $$G_{\hat{Y}} = \nabla_{\hat{Y}} \mathcal{L}$$：对 $$\tfrac{1}{2}(\hat{Y}_{t1} - Y_{t1})^2$$ 求偏导得 $$\hat{Y}_{t1} - Y_{t1}$$，代入 $$\hat{Y} = [5, 4]^\top$$ 和 $$Y = [3, 3]^\top$$，得

   $$
   G_{\hat{Y}} = \hat{Y} - Y = \begin{bmatrix} 5 - 3 \\ 4 - 3 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}
   $$

2. 反传穿过第二层 $$\hat{Y} = HW_2$$：将输入矩阵看作 $$H$$、权重看作 $$W_2$$，分别套用[式](#eq-grad-w)和[式](#eq-grad-x)。注意 $$H = \begin{bmatrix} 3 & 1 \\ 2 & 0 \end{bmatrix}$$ 转置后变为 $$H^\top = \begin{bmatrix} 3 & 2 \\ 1 & 0 \end{bmatrix}$$：

   $$
   \nabla_{W_2} \mathcal{L} = H^\top G_{\hat{Y}} = \begin{bmatrix} 3 & 2 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 8 \\ 2 \end{bmatrix}, \qquad
   G_H = \nabla_H \mathcal{L} = G_{\hat{Y}} W_2^\top = \begin{bmatrix} 2 \\ 1 \end{bmatrix}\begin{bmatrix} 2 & -1 \end{bmatrix} = \begin{bmatrix} 4 & -2 \\ 2 & -1 \end{bmatrix}
   $$

3. 反传穿过 ReLU 层 $$H = \mathrm{ReLU}(Z_1)$$：回顾前向保存的 $$Z_1 = \begin{bmatrix} 3 & 1 \\ 2 & -4 \end{bmatrix}$$，正数位置导数为 $$1$$，负数位置 $$-4$$ 导数为 $$0$$，因此导数掩码矩阵为 $$\mathrm{ReLU}'(Z_1) = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}$$。与上游传来的 $$G_H$$ 逐元素相乘，右下角的梯度 $$-1$$ 被截断为 $$0$$：

   $$
   G_{Z_1} = \nabla_{Z_1} \mathcal{L} = G_H \odot \mathrm{ReLU}'(Z_1) = \begin{bmatrix} 4 & -2 \\ 2 & -1 \end{bmatrix} \odot \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 4 & -2 \\ 2 & 0 \end{bmatrix}
   $$

4. 反传穿过第一层 $$Z_1 = XW_1$$：用前向保存的 $$X = \begin{bmatrix} 1 & 2 \\ 3 & -1 \end{bmatrix}$$（转置为 $$X^\top = \begin{bmatrix} 1 & 3 \\ 2 & -1 \end{bmatrix}$$）和刚刚算出的 $$G_{Z_1}$$ 套用[式](#eq-grad-w)与[式](#eq-grad-x)：

   $$
   \nabla_{W_1} \mathcal{L} = X^\top G_{Z_1} = \begin{bmatrix} 1 & 3 \\ 2 & -1 \end{bmatrix}\begin{bmatrix} 4 & -2 \\ 2 & 0 \end{bmatrix} = \begin{bmatrix} 10 & -2 \\ 6 & -4 \end{bmatrix}, \qquad
   \nabla_X \mathcal{L} = G_{Z_1} W_1^\top = \begin{bmatrix} 4 & -2 \\ 2 & 0 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 6 & 2 \\ 2 & 2 \end{bmatrix}
   $$

{% include figure.html src="/assets/images/math-05-chain-rule-matrix-calculus/02-two-layer-backprop.svg" alt="两层网络从输入 X 到损失 L=2.5 的前向激活值以及反向传播求得各层梯度的完整矩阵数值图" caption="图 2：两层网络手算实例的前向数值（上方蓝框）与反向传播各步梯度（下方红框）" %}

下面用 NumPy 运行同一组矩阵的反向传播公式，并逐个扰动 $$W_1$$ 的四个元素做中心差分检验：

```python
import numpy as np

X = np.array([[1.0,  2.0],
              [3.0, -1.0]])
Y_true = np.array([[3.0],
                   [3.0]])
W1 = np.array([[1.0, -1.0],
               [1.0,  1.0]])
W2 = np.array([[ 2.0],
               [-1.0]])

def forward_loss(W1_, W2_):
    Z1_ = X @ W1_
    H_ = np.maximum(0.0, Z1_)
    Y_hat_ = H_ @ W2_
    return 0.5 * float(np.sum((Y_hat_ - Y_true) ** 2))

Z1 = X @ W1
H = np.maximum(0.0, Z1)
Y_hat = H @ W2
L = 0.5 * float(np.sum((Y_hat - Y_true) ** 2))

G_Y = Y_hat - Y_true
grad_W2 = H.T @ G_Y
G_H = G_Y @ W2.T
G_Z1 = G_H * (Z1 > 0).astype(float)
grad_W1 = X.T @ G_Z1

eps = 1e-6
num_W1 = np.zeros_like(W1)
for i in range(2):
    for j in range(2):
        E = np.zeros_like(W1); E[i, j] = eps
        num_W1[i, j] = (forward_loss(W1 + E, W2) - forward_loss(W1 - E, W2)) / (2 * eps)

print("loss:", L)
print("grad_W2:\n", grad_W2)
print("grad_W1:\n", grad_W1)
print("max |grad_W1 - num_W1|:", f"{np.max(np.abs(grad_W1 - num_W1)):.2e}")
```

```text
loss: 2.5
grad_W2:
 [[8.]
 [2.]]
grad_W1:
 [[10. -2.]
 [ 6. -4.]]
max |grad_W1 - num_W1|: 5.59e-10
```

手算得到的 $$\nabla_{W_2} \mathcal{L}$$、$$\nabla_{W_1} \mathcal{L}$$ 与代码输出完全重合，与中心差分的偏差在 $$10^{-10}$$ 量级。

## 在大模型里

### 残差连接为什么能保住深层梯度

如果把 $$L$$ 层普通网络直接串联起来，按[式](#eq-multi-layer-chain)，第 $$1$$ 层收到的梯度要连乘 $$L$$ 个雅可比转置 $$J_1^\top J_2^\top \cdots J_L^\top \mathbf{g}_L$$。只要每层雅可比的奇异值普遍小于 $$1$$（例如早期用 Sigmoid 激活时导数上限只有 $$0.25$$，连乘 $$32$$ 层就缩成 $$0.25^{32} \approx 5.4 \times 10^{-20}$$），传到底层的梯度就会衰减到接近零，底层参数几乎无法更新。

Transformer 的每一个注意力子层和前馈子层外面都包着一层残差连接（Residual Connection），即把本层的输入 $$\mathbf{x}$$ 直接加到本层子模块 $$F(\mathbf{x})$$ 的输出上：

$$
\mathbf{y} = \mathbf{x} + F(\mathbf{x})
$$
{: #eq-residual }

在计算图上，$$\mathbf{x}$$ 分成了两条并联支路：一条是什么都不做的恒等直连支路（雅可比矩阵为单位矩阵 $$I$$），另一条是经过复杂非线性变换的 $$F(\mathbf{x})$$（雅可比矩阵记作 $$J_F$$）。按[串联相乘、并联相加](#ref-series-parallel)的规则，反向传播穿过这一层时梯度变为

$$
\nabla_{\mathbf{x}} \mathcal{L} = \left(I + J_F^\top\right)\nabla_{\mathbf{y}} \mathcal{L} = \nabla_{\mathbf{y}} \mathcal{L} + J_F^\top \nabla_{\mathbf{y}} \mathcal{L}
$$
{: #eq-residual-grad }

连续堆叠 $$L$$ 层残差模块后，总传递关系变成 $$\prod_{l=1}^{L} (I + J_{F, l}^\top)$$。把这个括号乘积展开，里面始终包含一项全选 $$I$$ 相乘得到的单位矩阵 $$I$$：顶层的梯度 $$\nabla_{\mathbf{x}_L} \mathcal{L}$$ 有一条不乘任何小于 $$1$$ 系数的直通支路直接加到底层，即便各层内部 $$J_{F, l}^\top$$ 很小，梯度信号也不会在途中消失。

### SwiGLU 门控前馈层的分叉反传

早期 Transformer 的前馈网络只有两块矩阵 $$Y = \mathrm{ReLU}(XW_1)W_2$$，同一路投影既提供特征数值，又靠自身正负号决定截断，一旦落入负半轴梯度就直接归零。Noam Shazeer 在 2020 年的对比实验中把门控线性单元引入前馈层，提出 SwiGLU 结构：把输入拆成两条独立线性支路，一路 $$V = XW_{\text{up}}$$ 不套激活函数、保留纯线性数值通道，另一路 $$\mathrm{SiLU}(XW_{\text{gate}})$$ 充当平滑连续的门控开关，两者逐元素相乘产生特征间的二阶乘积交互，同时让 $$V$$ 支路在反向传播时不必乘激活导数就能直接回传梯度。

为了让三块权重矩阵的总参数量与传统两块矩阵（中间维度 $$4d$$，总参数 $$2 \times d \times 4d = 8d^2$$）持平，SwiGLU 会把中间维度 $$d_{\text{ff}}$$ 从 $$4d$$ 缩减为 $$\tfrac{8}{3}d$$ 并向上对齐硬件友好的倍数（例如 $$d = 4096$$ 时 $$\tfrac{8}{3} \times 4096 \approx 10923$$，对齐 $$256$$ 的倍数即取 $$11008$$，三块矩阵合计约 $$3 \times d \times \tfrac{8}{3}d = 8d^2$$）。在完全相同的参数量与计算量预算下，实验测得 SwiGLU 的预训练损失与下游表现稳定优于普通 ReLU 和 GELU 前馈层（原论文也坦率指出，除门控调节与乘积交互外，这一优势主要是由受控实验确立的经验结论），随后被 PaLM、LLaMA、Qwen 等模型普遍沿用。

具体写成矩阵形式，给定输入 $$X \in \mathbb{R}^{T \times d}$$，先分叉算出门控分支 $$U = XW_{\text{gate}}$$ 和数值分支 $$V = XW_{\text{up}}$$（形状均为 $$T \times d_{\text{ff}}$$），对 $$U$$ 逐元素套用 SiLU 后与 $$V$$ 逐元素相乘得到 $$H$$，最后乘下投影矩阵 $$W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d}$$ 输出：

$$
U = XW_{\text{gate}}, \qquad V = XW_{\text{up}}, \qquad H = \mathrm{SiLU}(U) \odot V, \qquad Y = HW_{\text{down}}
$$
{: #eq-swiglu-fwd }

已知上游传回 $$G_Y = \nabla_Y \mathcal{L}$$，利用前面推过的公式就能把整块 SwiGLU 的反向传播一步步写出来：

1. 穿过 $$Y = HW_{\text{down}}$$：$$\nabla_{W_{\text{down}}} \mathcal{L} = H^\top G_Y$$，同时传回 $$G_H = G_Y W_{\text{down}}^\top$$。
2. 穿过逐元素乘法 $$H_{tq} = \mathrm{SiLU}(U_{tq})\,V_{tq}$$：对 $$V_{tq}$$ 求偏导时 $$\mathrm{SiLU}(U_{tq})$$ 是乘数系数，故 $$G_V = G_H \odot \mathrm{SiLU}(U)$$；对 $$U_{tq}$$ 求偏导时先乘 $$V_{tq}$$ 再乘 $$\mathrm{SiLU}'(U_{tq})$$，故 $$G_U = G_H \odot V \odot \mathrm{SiLU}'(U)$$。
3. 穿过两个并行的输入分支 $$U = XW_{\text{gate}}$$ 与 $$V = XW_{\text{up}}$$：两块权重的梯度分别为 $$\nabla_{W_{\text{gate}}} \mathcal{L} = X^\top G_U$$ 和 $$\nabla_{W_{\text{up}}} \mathcal{L} = X^\top G_V$$；而输入 $$X$$ 在前向时分叉进了 $$U$$ 和 $$V$$ 两路，按并联相加规则，传回给 $$X$$ 的总梯度是两路输入梯度之和：

   $$
   \nabla_X \mathcal{L} = G_U W_{\text{gate}}^\top + G_V W_{\text{up}}^\top
   $$
   {: #eq-swiglu-grad-x }

### 前向激活显存与激活重计算

回头看前面的所有反向公式：算线性层权重梯度[式](#eq-grad-w)要用前向输入 $$X$$，算 ReLU 梯度要用 $$Z_1$$ 的正负号，算 SwiGLU 梯度要用前向中间矩阵 $$U$$、$$V$$ 和 $$H$$。纯粹做推理（前向生成）时，第 $$l$$ 层算完第 $$l + 1$$ 层后，第 $$l$$ 层的中间激活张量就可以立刻释放或覆盖；但训练时必须把每一层的这些前向中间激活一直留在显存里，直到反向传播退回到该层算完梯度后才能释放。

具体算一下占用规模：一个 $$32$$ 层、隐藏维度 $$d = 4096$$、前馈维度 $$d_{\text{ff}} = 11008$$ 的模型，单条样本序列长度 $$T = 8192$$，使用 bf16（每个数 $$2$$ 字节）训练。仅一层 SwiGLU 里的 $$U$$ 和 $$V$$ 两个矩阵就要占 $$2 \times 8192 \times 11008 \times 2 \text{ 字节} \approx 344 \text{ MiB}$$，叠上 $$32$$ 层就是约 $$11 \text{ GB}$$，再加上注意力层的中间激活，总激活显存往往随批次大小 $$B$$ 和序列长度 $$T$$ 涨到几十 GB，甚至超过模型权重本身。

长序列训练常用的省显存手段叫激活重计算（Activation Checkpointing，也称梯度检查点）：前向传播时不再保存层内的 $$U, V, H$$ 等中间张量，只在每层入口处存下一份较小的层输入 $$X_l$$；等反向传播退回到第 $$l$$ 层时，临时拿 $$X_l$$ 重新跑一遍该层的前向计算把 $$U, V, H$$ 现算出来，用完立刻丢弃。这样以多做约三分之一前向计算的代价，换取激活显存占用大幅下降。

下表汇总了本篇推导的复合求导与神经网络常见层反向传播规则（其中 $$G$$ 均表示标量损失 $$\mathcal{L}$$ 对对应变量的梯度）：

| 前向表达式 | 反向传播梯度公式 | 需保存的前向信息 | 备注 |
| --- | --- | --- | --- |
| $$y = f(g(x))$$（标量串联） | $$\mathrm{d}y / \mathrm{d}x = f'(g(x))\,g'(x)$$ | $$x,\; g(x)$$ | 局部放大倍数连乘 |
| $$x \to u_1, \dots, u_m \to \mathcal{L}$$（分叉汇合） | $$\partial \mathcal{L} / \partial x = \sum_{k=1}^m (\partial \mathcal{L} / \partial u_k)(\partial u_k / \partial x)$$ | 各支路中间值 | 单路相乘，汇合相加 |
| $$\mathbf{z} = \mathbf{g}(\mathbf{x})$$（一般向量层） | $$G_{\mathbf{x}} = J^\top G_{\mathbf{z}}$$，其中 $$J_{ij} = \partial z_i / \partial x_j$$ | 视具体函数而定 | 雅可比 $$m \times n$$ 转置后左乘 |
| $$\mathbf{h} = \phi(\mathbf{z})$$（逐元素激活） | $$G_{\mathbf{z}} = G_{\mathbf{h}} \odot \phi'(\mathbf{z})$$ | $$\mathbf{z}$$（Sigmoid 可存 $$\mathbf{h}$$） | 对角雅可比退化为逐元素乘 |
| $$Y_{tq} = (XW)_{tq} + b_q$$（批次线性层） | $$G_W = X^\top G_Y$$，$$G_X = G_Y W^\top$$，$$G_{b_j} = \sum_{t=1}^T (G_Y)_{tj}$$ | 输入矩阵 $$X$$（及权重 $$W$$） | 可用形状匹配核对转置位置 |
| $$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$$（残差连接） | $$G_{\mathbf{x}} = G_{\mathbf{y}} + J_F^\top G_{\mathbf{y}}$$ | $$F$$ 内部所需激活 | 恒等支路提供无衰减梯度通道 |
| $$H = A \odot V$$（逐元素门控乘积） | $$G_A = G_H \odot V$$，$$G_V = G_H \odot A$$ | 两个分支矩阵 $$A,\; V$$ | SwiGLU 门控层的核心反传步 |

## 参考资料

- Marc Peter Deisenroth、A. Aldo Faisal、Cheng Soon Ong，[Mathematics for Machine Learning](https://mml-book.github.io/)，Cambridge University Press，2020，第 5 章 Vector Calculus：5.2.2 Chain Rule、5.3 Gradient of Matrices、5.6 Backpropagation and Automatic Differentiation。
- Ian Goodfellow、Yoshua Bengio、Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/)，MIT Press，2016，第 6.5 节 Back-Propagation and Other Differentiation Algorithms。
- Andreas Griewank、Andrea Walther，*Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*（第 2 版），SIAM，2008（前向模式与反向模式自动微分的计算复杂度分析）。
- Kaiming He、Xiangyu Zhang、Shaoqing Ren、Jian Sun，[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)，CVPR 2016（残差连接及其梯度传播性质）。
- Noam Shazeer，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)，arXiv 2020（SwiGLU 前馈层结构与同等参数量下的对比实验）。
- Tianqi Chen、Bing Xu、Chiyuan Zhang、Carlos Guestrin，[Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)，arXiv 2016（激活重计算 / Gradient Checkpointing）。
