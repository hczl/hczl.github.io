---
title: "大模型的数学基础（四）：导数、偏导与梯度"
description: "从一元导数的一阶线性近似和三种激活函数的导数出发，用可手算的二元二次型推一遍偏导数、梯度、方向导数与海森矩阵，最后连接数值差分检验、梯度裁剪与正则化惩罚。"
date: 2026-11-30 09:00:00 +0800
tags: [数学, 微积分]
math: true
series: math
series_order: 4
---

前三篇讲的向量、矩阵、投影和奇异值分解（SVD），描述的都是参数固定时数据如何一步步变换。模型训练要解决的是反过来的问题：给定输入和期望输出，先用一个标量损失 $$\mathcal{L}$$ 度量当前预测偏离目标有多远，再反复微调模型里的几十亿个参数，让 $$\mathcal{L}$$ 逐渐变小。每个参数调大一点会让损失上升还是下降、幅度有多大，以及几十亿个参数同时调整时应该朝哪个方向移动，这些问题都要靠微积分里的导数、偏导数与梯度来回答。

多层网络里复合函数逐层求导用到的链式法则和矩阵求导留到下一篇。文中验证代码在 Python 3.9.6、NumPy 2.0.2 下运行。

## 导数与一阶线性近似

先看只有一个可调参数的情况。设函数为 $$f(x) = x^2$$，当前参数取 $$x = 3$$，函数值为 $$f(3) = 9$$。如果把 $$x$$ 稍微调大一点，比如加上一个很小的增量 $$h = 0.01$$，函数值变为 $$3.01^2 = 9.0601$$，增加了 $$0.0601$$，大约是输入变动量的 $$6$$ 倍。把增量 $$h$$ 写得更一般一些，函数变化量与输入增量之比为

$$
\frac{f(3 + h) - f(3)}{h} = \frac{(3 + h)^2 - 9}{h} = \frac{6h + h^2}{h} = 6 + h
$$

当 $$h$$ 趋近于 $$0$$ 时，后面的 $$h$$ 消失，比值收敛到 $$6$$。对一般的单变量函数 $$f(x)$$，在 $$x$$ 处给自变量加上微小增量 $$h$$，函数值的变化量除以 $$h$$ 在 $$h \to 0$$ 时的极限称为 $$f$$ 在 $$x$$ 处的导数：

$$
f'(x) = \frac{\mathrm{d}f}{\mathrm{d}x} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$
{: #eq-deriv-def }

几何上，$$f'(x)$$ 是函数曲线在点 $$(x, f(x))$$ 处的切线斜率。在数值优化里，我们经常反过来问：已知 $$x$$ 处的函数值 $$f(x)$$ 和斜率 $$f'(x)$$，把输入微调一个很小的量 $$h$$，输出大约会变到哪里？把[式](#eq-deriv-def)里的极限去掉、两边同乘 $$h$$ 并把 $$f(x)$$ 移到右边，就得到用切线代替原曲线的一阶线性近似：

$$
f(x + h) \approx f(x) + f'(x)\,h
$$
{: #eq-linear-approx-1d }

导数 $$f'(x)$$ 相当于局部放大倍数：在 $$x$$ 附近把输入变动 $$h$$，输出大约跟着变动 $$f'(x)\,h$$。回到 $$f(x) = x^2$$ 在 $$x = 3$$ 处的例子，代入 $$f(3) = 9$$、$$f'(3) = 6$$ 和 $$h = 0.01$$，[式](#eq-linear-approx-1d)给出 $$9 + 6 \times 0.01 = 9.06$$，与精确值 $$9.0601$$ 只差二次项 $$h^2 = 0.0001$$。如果 $$f'(x) > 0$$，增大 $$x$$（取 $$h > 0$$）会让函数值上升；如果 $$f'(x) < 0$$，增大 $$x$$ 会让函数值下降；如果 $$f'(x) = 0$$，切线水平，仅靠一阶近似无法判断增减。

后续推导频繁用到的几条基本求导规则先列在这里备查：幂函数 $$(x^k)' = k x^{k-1}$$，指数函数 $$(e^x)' = e^x$$，以 $$e$$ 为底的自然对数 $$(\ln x)' = 1/x$$（机器学习文献里通常把自然对数直接简写为 $$\log x$$，要求 $$x > 0$$）；常数倍与和差的导数等于导数的常数倍与和差；乘积法则为 $$(uv)' = u'v + uv'$$，商法则为 $$(u/v)' = (u'v - uv') / v^2$$。

神经网络的每一层通常包含一次矩阵乘法和一次逐元素的非线性变换。按第一篇的[矩阵乘法结合律](/notes/math-01-vectors-matrices/#ref-matmul-assoc)，如果把多个线性层直接拼在一起，结果仍然等价于单个矩阵相乘，模型无法表达非线性关系；因此在相邻线性层之间需要对向量的每个分量单独套上一个非线性标量函数，这类函数称为激活函数（Activation Function）。训练时必须对激活函数求导，下面用上面的基本法则算出最常见的三种：

1. 修正线性单元（Rectified Linear Unit，简称 ReLU）：$$\mathrm{ReLU}(x) = \max(0, x)$$，作用是保留正数、把所有负数置零。当 $$x > 0$$ 时函数等于 $$x$$，导数恒为 $$1$$；当 $$x < 0$$ 时函数恒为 $$0$$，导数恒为 $$0$$。在折点 $$x = 0$$ 处，从左侧逼近的斜率为 $$0$$，从右侧逼近的斜率为 $$1$$，左右极限不相等，按[式](#eq-deriv-def)不存在唯一导数。对于这类带尖角的凸函数，优化里会取左右斜率之间（这里即 $$[0, 1]$$ 区间内）的一个数作为替代斜率，称为次梯度（Subgradient）；深度学习框架在 $$x = 0$$ 处通常约定取 $$0$$。正半轴斜率恒为 $$1$$，使梯度穿过很多层也不会因为激活函数而衰减；但如果某个神经元的输入长期落在负半轴，导数一直是 $$0$$，对应权重就收不到更新信号。

2. Sigmoid 函数（也称 Logistic 函数）：$$\sigma(x) = \dfrac{1}{1 + e^{-x}}$$，把任意实数平滑压缩到 $$(0, 1)$$ 区间内，常用来把实数映射成概率或门控系数。为了避免直接对负指数 $$e^{-x}$$ 套商法则，先给分子分母同乘 $$e^x$$ 消掉负号，改写成 $$\dfrac{e^x}{e^x + 1}$$。设 $$u = e^x$$、$$v = e^x + 1$$，两者导数都是 $$e^x$$，代入商法则 $$(u/v)' = (u'v - uv') / v^2$$ 并把分子中的 $$e^{2x}$$ 抵消：

   $$
   \sigma'(x) = \frac{e^x(e^x + 1) - e^x \cdot e^x}{(e^x + 1)^2} = \frac{e^x}{(e^x + 1)^2} = \frac{e^x}{e^x + 1} \cdot \frac{1}{e^x + 1} = \sigma(x)\bigl(1 - \sigma(x)\bigr)
   $$
   {: #eq-sigmoid-deriv }

   最后一步用到了 $$\dfrac{1}{e^x + 1} = \dfrac{(e^x + 1) - e^x}{e^x + 1} = 1 - \sigma(x)$$。这意味着导数可以由前向算出来的 $$\sigma(x)$$ 直接求出，不必重复计算指数。把 $$\sigma(1 - \sigma)$$ 配方成 $$0.25 - (\sigma - 0.5)^2$$ 可以看出，由于 $$\sigma(x) \in (0, 1)$$，导数在 $$\sigma = 0.5$$（对应 $$e^{-x} = 1$$，即 $$x = 0$$）处取得最大值 $$0.25$$；一旦 $$\lvert x \rvert$$ 变大，例如 $$x = 6$$ 时 $$\sigma(6) \approx 0.9975$$，代入[式](#eq-sigmoid-deriv)得 $$\sigma'(6) \approx 0.9975 \times (1 - 0.9975) \approx 0.0025$$，曲线两端几乎水平，梯度信号在这类饱和区会迅速衰减。

3. SiLU（Sigmoid Linear Unit，也称 Swish）：$$\mathrm{SiLU}(x) = x\,\sigma(x)$$，相当于用 Sigmoid 输出的 $$(0, 1)$$ 系数去缩放输入 $$x$$ 本身。Qwen、LLaMA 等大模型前馈网络中常用的门控结构 SwiGLU（Swish-Gated Linear Unit）就采用它作为激活函数。令 $$u = x$$、$$v = \sigma(x)$$，按乘积法则 $$(uv)' = u'v + uv'$$ 展开，再代入[式](#eq-sigmoid-deriv)：

   $$
   \mathrm{SiLU}'(x) = 1 \cdot \sigma(x) + x\,\sigma'(x) = \sigma(x) + x\,\sigma(x)\bigl(1 - \sigma(x)\bigr)
   $$
   {: #eq-silu-deriv }

   SiLU 在整条实轴上处处光滑可导：当 $$x$$ 很大时 $$\sigma(x) \to 1$$，导数趋近于 $$1$$；当 $$x$$ 负得很多时 $$\sigma(x) \to 0$$，导数平滑趋近于 $$0$$。令[式](#eq-silu-deriv)等于 $$0$$，提取公因式得 $$\sigma(x)\bigl(1 + x(1 - \sigma(x))\bigr) = 0$$；由于 $$\sigma(x) > 0$$ 恒成立，只需 $$1 + x\bigl(1 - \sigma(x)\bigr) = 0$$，数值求解可得 $$x \approx -1.28$$，函数在此处取到极小值约 $$-0.2785$$。因此负半轴靠近原点的一段保留了非零斜率，不像 ReLU 在 $$0$$ 处发生硬截断。

{% include figure.html src="/assets/images/math-04-derivatives-gradients/01-activations-derivatives.svg" alt="ReLU、Sigmoid 和 SiLU 三种激活函数及其导数曲线对比" caption="图 1：三种常用激活函数（蓝实线）与各自的导数（红虚线）" %}

下面用代码核对 Sigmoid 和 SiLU 在几个代表点上的导数值：

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

xs = np.array([-2.0, -1.28, 0.0, 2.0, 6.0])
s = sigmoid(xs)
sig_grad = s * (1.0 - s)
silu_grad = s + xs * sig_grad

print("x:       ", xs)
print("sigmoid':", sig_grad.round(4))
print("silu:    ", (xs * s).round(4))
print("silu':   ", silu_grad.round(4))
```

```text
x:        [-2.   -1.28  0.    2.    6.  ]
sigmoid': [0.105  0.1702 0.25   0.105  0.0025]
silu:     [-0.2384 -0.2785  0.      1.7616  5.9852]
silu':    [-9.0800e-02 -3.0000e-04  5.0000e-01  1.0908e+00  1.0123e+00]
```

在 $$x = 2$$ 处，$$\mathrm{SiLU}'(2) \approx 1.0908$$，略大于 $$1$$：观察[式](#eq-silu-deriv)，正半轴上除了第一项 $$\sigma(2) \approx 0.8808$$ 接近 $$1$$ 之外，第二项 $$2\,\sigma'(2) \approx 0.2100$$ 也为正（$$\sigma(x)$$ 自身还在向 $$1$$ 上升），两项相加使斜率暂时超过 $$1$$。

## 偏导数

真实模型的损失函数有大量参数，输入是一个列向量 $$\mathbf{x} = [x_1, x_2, \dots, x_n]^\top \in \mathbb{R}^n$$，输出仍然是一个标量。同时变动所有坐标很难直接分析变化率，最自然的拆解办法是每次只放开一个变量 $$x_i$$ 变动，把其余 $$n - 1$$ 个变量暂时固定为常数，这时问题又退回了一元导数。由此求出的变化率称为 $$f$$ 对 $$x_i$$ 的偏导数：

$$
\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(x_1, \dots, x_i + h, \dots, x_n) - f(x_1, \dots, x_n)}{h}
$$
{: #eq-partial-def }

后面几节都沿用同一个可手算的二元函数：

$$
f(x_1, x_2) = 2x_1^2 + x_1 x_2 + x_2^2
$$
{: #eq-example-f }

选定基准点 $$\mathbf{x} = [1, 2]^\top$$（即 $$x_1 = 1,\; x_2 = 2$$），此处函数值为 $$f(1, 2) = 2(1)^2 + 1 \times 2 + 2^2 = 8$$。分别对两个自变量求偏导：

- 对 $$x_1$$ 求偏导时把 $$x_2$$ 看作常数：$$2x_1^2$$ 求导得 $$4x_1$$，交叉项 $$x_1 x_2$$ 里 $$x_2$$ 是常数系数、求导得 $$x_2$$，纯常数项 $$x_2^2$$ 求导得 $$0$$，合计 $$\dfrac{\partial f}{\partial x_1} = 4x_1 + x_2$$。代入 $$(1, 2)$$ 得到 $$4 \times 1 + 2 = 6$$。
- 对 $$x_2$$ 求偏导时把 $$x_1$$ 看作常数：$$2x_1^2$$ 求导得 $$0$$，$$x_1 x_2$$ 求导得 $$x_1$$，$$x_2^2$$ 求导得 $$2x_2$$，合计 $$\dfrac{\partial f}{\partial x_2} = x_1 + 2x_2$$。代入 $$(1, 2)$$ 得到 $$1 + 2 \times 2 = 5$$。

这两个数字的含义很具体：站在 $$(1, 2)$$ 这个位置，如果只把 $$x_1$$ 调大一点（沿横轴正方向移动），函数值按 $$6$$ 倍速率增长；只把 $$x_2$$ 调大一点（沿纵轴正方向移动），函数值按 $$5$$ 倍速率增长。

## 梯度与方向导数

把标量函数 $$f: \mathbb{R}^n \to \mathbb{R}$$ 对全部 $$n$$ 个自变量的偏导数按原顺序排成一个列向量，称为 $$f$$ 在 $$\mathbf{x}$$ 处的梯度：

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial f}{\partial x_1} \\[6pt] \vdots \\[6pt] \dfrac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n
$$
{: #eq-grad-def }

需要指明对哪个变量求梯度时，在符号右下角标出变量名，写作 $$\nabla_{\mathbf{x}} f$$。标量对 $$n$$ 维列向量求梯度，得到的仍是 $$n$$ 维列向量，与自变量形状完全一致。对[式](#eq-example-f)而言，$$\nabla f(x_1, x_2) = [4x_1 + x_2,\; x_1 + 2x_2]^\top$$，在点 $$(1, 2)$$ 处为 $$\nabla f(1, 2) = [6, 5]^\top$$。

偏导数回答的是单轴变动的影响。如果所有坐标同时发生微小位移 $$\Delta \mathbf{x} = [\Delta x_1, \dots, \Delta x_n]^\top$$，总的函数值大约变化多少？当各个偏导数在 $$\mathbf{x}$$ 附近连续（函数在该点可微）时，各分量微小变动交叉产生的影响属于高阶小量，总变化量在一阶近似下等于每个坐标单独引起的变化量之和。借助第二篇的[点积定义](/notes/math-02-dot-norm-projection/#eq-dot)，多元函数的一阶线性近似可以写成紧凑的向量形式：

$$
f(\mathbf{x} + \Delta \mathbf{x}) \approx f(\mathbf{x}) + \sum_{i=1}^n \frac{\partial f}{\partial x_i}\Delta x_i = f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \Delta \mathbf{x}
$$
{: #eq-linear-approx-nd }

拿[式](#eq-example-f)在 $$(1, 2)$$ 处检验一下：已知 $$f(1, 2) = 8$$、$$\nabla f(1, 2) = [6, 5]^\top$$，若取微小位移 $$\Delta \mathbf{x} = [0.01, -0.02]^\top$$（即 $$x_1$$ 增加 $$0.01$$、$$x_2$$ 减少 $$0.02$$），代入[式](#eq-linear-approx-nd)算出 $$8 + 6 \times 0.01 + 5 \times (-0.02) = 8 + 0.06 - 0.10 = 7.96$$；直接代回原函数算精确值，$$f(1.01, 1.98) = 2(1.0201) + 1.01 \times 1.98 + 3.9204 = 7.9604$$，两者误差只有 $$0.0004$$。

接下来回答多维空间里的核心问题：站在点 $$\mathbf{x}$$ 处，朝哪个方向移动能让函数值上升或下降得最快？为了公平比较不同方向，先限定前进方向为长度为 $$1$$ 的单位向量 $$\mathbf{u}$$（满足 $$\lVert \mathbf{u} \rVert_2 = 1$$），避免把步长大小混进方向里。选定 $$\mathbf{u}$$ 之后，沿这个方向迈出很小的步长 $$t > 0$$，即令位移 $$\Delta \mathbf{x} = t\,\mathbf{u}$$，函数值对步长 $$t$$ 的变化率称为 $$f$$ 在点 $$\mathbf{x}$$ 处沿方向 $$\mathbf{u}$$ 的方向导数，记作 $$D_{\mathbf{u}} f(\mathbf{x})$$（这里 $$D$$ 取自导数 Derivative 的首字母，下标 $$\mathbf{u}$$ 标明方向，$$(\mathbf{x})$$ 标明求导位置，整体表示一个标量变化率，并非矩阵与函数相乘）。

前一节的偏导数其实就是方向导数只沿坐标轴移动的特例：在二元函数里取横轴正方向 $$\mathbf{u} = [1, 0]^\top$$，位移只改变第一个坐标，$$D_{[1,0]^\top} f(\mathbf{x})$$ 就是 $$\partial f / \partial x_1$$；取纵轴正方向 $$\mathbf{u} = [0, 1]^\top$$ 时，$$D_{[0,1]^\top} f(\mathbf{x})$$ 就是 $$\partial f / \partial x_2$$。对于任意斜向的单位向量 $$\mathbf{u}$$，把 $$\Delta \mathbf{x} = t\,\mathbf{u}$$ 代入[式](#eq-linear-approx-nd)可得 $$f(\mathbf{x} + t\mathbf{u}) - f(\mathbf{x}) \approx \nabla f(\mathbf{x})^\top (t\mathbf{u}) = t\,\nabla f(\mathbf{x})^\top \mathbf{u}$$，两边同除以 $$t$$ 再令 $$t \to 0$$（高阶余项除以 $$t$$ 后趋近于 $$0$$），得到

$$
D_{\mathbf{u}} f(\mathbf{x}) = \lim_{t \to 0} \frac{f(\mathbf{x} + t\mathbf{u}) - f(\mathbf{x})}{t} = \nabla f(\mathbf{x})^\top \mathbf{u}
$$
{: #eq-dir-deriv }

再把第二篇[点积的几何形式](/notes/math-02-dot-norm-projection/#eq-dot-geo)代入右边，设单位方向 $$\mathbf{u}$$ 与梯度 $$\nabla f(\mathbf{x})$$（假设 $$\nabla f(\mathbf{x}) \ne \mathbf{0}$$）的夹角为 $$\theta$$，利用 $$\lVert \mathbf{u} \rVert_2 = 1$$ 得到

$$
D_{\mathbf{u}} f(\mathbf{x}) = \lVert \nabla f(\mathbf{x}) \rVert_2 \, \lVert \mathbf{u} \rVert_2 \cos\theta = \lVert \nabla f(\mathbf{x}) \rVert_2 \cos\theta
$$
{: #eq-dir-deriv-geo }

站在固定的点 $$\mathbf{x}$$ 处，梯度 $$\nabla f(\mathbf{x})$$ 及其长度 $$\lVert \nabla f(\mathbf{x}) \rVert_2$$ 都是已知定值；在[式](#eq-dir-deriv-geo)里，尝试不同的单位向量 $$\mathbf{u}$$ 唯一改变的只有夹角 $$\theta$$（其中 $$\cos\theta \in [-1, 1]$$）。由此可以直接求出三个特殊方向上的 $$\mathbf{u}$$，对应梯度的三条几何性质：

1. 梯度指向局部上升最快的方向。要让[式](#eq-dir-deriv-geo)最大，只需取 $$\cos\theta = 1$$（即 $$\theta = 0^\circ$$），让 $$\mathbf{u}$$ 与梯度 $$\nabla f(\mathbf{x})$$ 同向。因为规定了 $$\mathbf{u}$$ 的长度必须为 $$1$$，按第二篇的[向量归一化](/notes/math-02-dot-norm-projection/#eq-norm-unit)把梯度除以自身长度，就求出了最快上升的单位向量 $$\mathbf{u}_{\max} = \nabla f(\mathbf{x}) / \lVert \nabla f(\mathbf{x}) \rVert_2$$，此时方向导数达到最大值 $$\lVert \nabla f(\mathbf{x}) \rVert_2$$。以点 $$(1, 2)$$ 为例，前面已算出 $$\nabla f(1, 2) = [6, 5]^\top$$，它的长度为 $$\lVert \nabla f(1, 2) \rVert_2 = \sqrt{6^2 + 5^2} = \sqrt{61} \approx 7.81$$，因此最快上升的单位方向是 $$\mathbf{u}_{\max} = [6, 5]^\top / \sqrt{61}$$；沿该方向的变化率即 $$\sqrt{61} \approx 7.81$$，比单走横轴（$$6$$）或单走纵轴（$$5$$）都大。
2. <span id="ref-grad-descent-dir">负梯度指向局部下降最快的方向。</span>要让[式](#eq-dir-deriv-geo)最小，只需取 $$\cos\theta = -1$$（即 $$\theta = 180^\circ$$），让 $$\mathbf{u}$$ 与梯度反向，即取 $$\mathbf{u}_{\min} = -\nabla f(\mathbf{x}) / \lVert \nabla f(\mathbf{x}) \rVert_2$$，此时单位步长的变化率达到最小值 $$-\lVert \nabla f(\mathbf{x}) \rVert_2$$（在 $$(1, 2)$$ 处为 $$\mathbf{u}_{\min} = [-6, -5]^\top / \sqrt{61}$$，变化率为 $$-\sqrt{61}$$）。训练神经网络的目标是减小损失，因此每一步都把参数朝负梯度方向微调。
3. 梯度处处垂直于等高线。在平面上把所有满足 $$f(x_1, x_2) = c$$ 的点连起来称为等高线（高维空间里叫等值面）。沿着等高线的切线方向 $$\mathbf{u}$$ 迈出一小步，函数值保持 $$c$$ 不变，一阶变化率 $$D_{\mathbf{u}} f(\mathbf{x}) = 0$$；对照[式](#eq-dir-deriv)和[式](#eq-dir-deriv-geo)可知 $$\nabla f(\mathbf{x})^\top \mathbf{u} = 0$$，即 $$\cos\theta = 0,\; \theta = 90^\circ$$。例如在 $$(1, 2)$$ 处函数值为 $$f(1, 2) = 8$$、梯度为 $$[6, 5]^\top$$，设过该点的等高线 $$f = 8$$ 的切线方向向量为 $$\mathbf{t} = [t_1, t_2]^\top$$，由点积为零列出 $$6t_1 + 5t_2 = 0$$，取一组非零解 $$\mathbf{t} = [-5, 6]^\top$$（单位化后为 $$[-5, 6]^\top / \sqrt{61}$$），就求出了该点处等高线的切线方向。

读等高线图时需要注意一点：负梯度保证的是在无穷小步长、欧氏距离（L2 范数）相等的前提下局部降得最快，但它不一定从当前点笔直指向全局最低点。看一个扁平峡谷状的函数 $$h(x_1, x_2) = 10x_1^2 + x_2^2$$：两项平方都非负，仅在原点 $$(0, 0)$$ 处取到全局最小值 $$0$$。站在点 $$(1, 1)$$ 处，笔直指向原点 $$(0, 0)$$ 的位移方向是终点减起点 $$[0, 0]^\top - [1, 1]^\top = [-1, -1]^\top$$；而对 $$h$$ 求偏导得 $$\nabla h(x_1, x_2) = [20x_1,\; 2x_2]^\top$$，代入 $$(1, 1)$$ 算出的负梯度却是 $$-\nabla h(1, 1) = [-20, -2]^\top$$。由于横轴方向的坡度是纵轴的 $$10$$ 倍，垂直于等高线的负梯度几乎横着指向对面的陡壁。如果沿负梯度走固定步长，迭代轨迹会在两侧谷壁之间来回折返，第 11 篇讲梯度下降与动量优化器时会专门讨论这类地形。

{% include figure.html src="/assets/images/math-04-derivatives-gradients/02-contour-gradient.svg" alt="左图展示二元二次型的梯度垂直于椭圆等高线切线，右图展示狭长峡谷中负梯度方向与直指谷底方向的偏离" caption="图 2：左图在 (1, 2) 处梯度与等高线切线垂直；右图在狭长峡谷 (1, 1) 处负梯度偏向陡峭的横轴方向，并不直指谷底 (0, 0)" %}

## 对向量和二次型求梯度

实际公式里的标量损失通常写成向量和矩阵的乘积，而不是把几十个分量逐项写开。其中最常见的是三类标量函数：与常向量的点积 $$\mathbf{a}^\top \mathbf{x}$$、L2 范数的平方 $$\lVert \mathbf{x} \rVert_2^2$$，以及把向量各个分量两两相乘再加权求和得到的 $$\mathbf{x}^\top A \mathbf{x}$$（每一项都是两个自变量相乘，不含一次项和常数项，这类函数统称为二次型，例如[式](#eq-example-f)的 $$2x_1^2 + x_1 x_2 + x_2^2$$）。

对这类表达式求梯度，不需要死记整套矩阵求导口诀，只需回到第一篇[按分量展开求和](/notes/math-01-vectors-matrices/#eq-matvec-rows)的写法，先对第 $$i$$ 个分量 $$x_i$$ 求偏导，再把 $$i = 1, \dots, n$$ 拼回列向量：

1. 线性函数（与常向量的点积）$$g_1(\mathbf{x}) = \mathbf{a}^\top \mathbf{x} = \sum_{j=1}^n a_j x_j$$。对某个固定的 $$x_i$$ 求偏导时，求和号里只有 $$j = i$$ 这一项含有 $$x_i$$，导数为 $$a_i$$，其余各项都是常数、导数为 $$0$$。把 $$i = 1, \dots, n$$ 排成列向量，得到

   $$
   \nabla_{\mathbf{x}} (\mathbf{a}^\top \mathbf{x}) = \mathbf{a}
   $$
   {: #eq-grad-linear }

   这与一元函数 $$(ax)' = a$$ 一一对应。因为 $$\mathbf{x}^\top \mathbf{a} = \mathbf{a}^\top \mathbf{x}$$ 是同一个标量，$$\nabla_{\mathbf{x}} (\mathbf{x}^\top \mathbf{a})$$ 同样等于列向量 $$\mathbf{a}$$。

2. [L2 范数](/notes/math-02-dot-norm-projection/#eq-l2)的平方 $$g_2(\mathbf{x}) = \lVert \mathbf{x} \rVert_2^2 = \mathbf{x}^\top \mathbf{x} = \sum_{j=1}^n x_j^2$$。对 $$x_i$$ 求偏导时只剩 $$j = i$$ 那一项 $$(x_i^2)' = 2x_i$$，排成列向量得到

   $$
   \nabla_{\mathbf{x}} \lVert \mathbf{x} \rVert_2^2 = 2\mathbf{x}
   $$
   {: #eq-grad-l2 }

3. 一般二次型 $$g_3(\mathbf{x}) = \mathbf{x}^\top A \mathbf{x}$$，其中方阵 $$A \in \mathbb{R}^{n \times n}$$ 不一定对称。先用二元情况（$$n = 2$$）看清结构：把 $$\mathbf{x}^\top A \mathbf{x}$$ 完全展开只有四项，即 $$A_{11}x_1^2 + A_{12}x_1 x_2 + A_{21}x_2 x_1 + A_{22}x_2^2$$。对 $$x_1$$ 求偏导得 $$2A_{11}x_1 + A_{12}x_2 + A_{21}x_2$$；把 $$2A_{11}x_1$$ 拆成两份 $$A_{11}x_1 + A_{11}x_1$$ 分别配对，前一组 $$A_{11}x_1 + A_{12}x_2$$ 正好是 $$A\mathbf{x}$$ 的第 $$1$$ 个分量，后一组 $$A_{11}x_1 + A_{21}x_2$$ 正好是 $$A^\top \mathbf{x}$$ 的第 $$1$$ 个分量。

   推广到任意 $$n$$ 维也是同一套拆分。先算矩阵乘向量第 $$j$$ 个分量 $$(A\mathbf{x})_j = \sum_{k=1}^n A_{jk} x_k$$，再与 $$\mathbf{x}$$ 做点积写成双重求和：

   $$
   \mathbf{x}^\top A \mathbf{x} = \sum_{j=1}^n x_j (A\mathbf{x})_j = \sum_{j=1}^n \sum_{k=1}^n A_{jk} x_j x_k
   $$

   固定下标 $$i$$，双重求和里含 $$x_i$$ 的项只落在第 $$i$$ 行与第 $$i$$ 列，分成三部分对 $$x_i$$ 求偏导：第 $$i$$ 行其余 $$n - 1$$ 项 $$\sum_{k \ne i} A_{ik} x_i x_k$$ 求导得 $$\sum_{k \ne i} A_{ik} x_k$$；第 $$i$$ 列其余 $$n - 1$$ 项 $$\sum_{j \ne i} A_{ji} x_j x_i$$ 求导得 $$\sum_{j \ne i} A_{ji} x_j$$；行列交叉处的对角项 $$A_{ii} x_i^2$$ 求导得 $$2A_{ii} x_i = A_{ii} x_i + A_{ii} x_i$$。把两份 $$A_{ii} x_i$$ 分别补进前面两个缺一项的求和里（第二组再用转置定义 $$A_{ji} = (A^\top)_{ij}$$）：

   $$
   \frac{\partial}{\partial x_i}(\mathbf{x}^\top A \mathbf{x}) = \left(\sum_{k \ne i} A_{ik} x_k + A_{ii} x_i\right) + \left(\sum_{j \ne i} A_{ji} x_j + A_{ii} x_i\right) = \sum_{k=1}^n A_{ik} x_k + \sum_{j=1}^n A_{ji} x_j = (A\mathbf{x})_i + (A^\top \mathbf{x})_i
   $$

   把 $$i = 1, \dots, n$$ 拼回列向量，得到一般二次型的梯度公式：

   $$
   \nabla_{\mathbf{x}} (\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\mathbf{x}
   $$
   {: #eq-grad-quad }

   当 $$A$$ 是实对称矩阵（$$A^\top = A$$）时，[式](#eq-grad-quad)简化为常用的 $$2A\mathbf{x}$$。

拿[式](#eq-example-f)里的 $$f(x_1, x_2) = 2x_1^2 + x_1 x_2 + x_2^2$$ 核对一下。对照 $$A_{11}x_1^2 + (A_{12} + A_{21})x_1 x_2 + A_{22}x_2^2$$，对角元素固定为 $$A_{11} = 2,\; A_{22} = 1$$，而交叉项系数只需满足 $$A_{12} + A_{21} = 1$$。如果把 $$1$$ 平分给上下三角（取 $$A_{12} = A_{21} = 0.5$$），得到对称矩阵 $$A = \begin{bmatrix} 2 & 0.5 \\ 0.5 & 1 \end{bmatrix}$$，在 $$\mathbf{x} = [1, 2]^\top$$ 处套用 $$2A\mathbf{x}$$ 算出 $$\begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}\begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 6 \\ 5 \end{bmatrix}$$；如果把交叉项全放在右上角（取 $$B_{12} = 1,\; B_{21} = 0$$），写成非对称矩阵 $$B = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$$，展开 $$\mathbf{x}^\top B \mathbf{x}$$ 仍是同一个函数，此时 $$B + B^\top = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix} + \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}$$，代入[式](#eq-grad-quad)算 $$(B + B^\top)\mathbf{x}$$ 同样得到 $$[6, 5]^\top$$，与手算偏导完全一致：

```python
import numpy as np

A = np.array([[2.0, 0.5],
              [0.5, 1.0]])      # 对称写法
B = np.array([[2.0, 1.0],
              [0.0, 1.0]])      # 非对称写法，展开后是同一个二次型
x = np.array([1.0, 2.0])
dx = np.array([0.01, -0.02])

grad_sym = 2 * A @ x
grad_gen = (B + B.T) @ x
f_x = float(x @ B @ x)
f_next = float((x + dx) @ B @ (x + dx))

print("grad_sym:", grad_sym, "grad_gen:", grad_gen)
print("exact:", round(f_next, 6), "linear approx:", round(f_x + float(grad_sym @ dx), 6))
```

```text
grad_sym: [6. 5.] grad_gen: [6. 5.]
exact: 7.9604 linear approx: 7.96
```

## 二阶偏导与海森矩阵

找到了梯度等于零的点，还不能立刻断定它就是损失最低的谷底。先看一元函数：一阶导数 $$f'(x) = 0$$ 只说明切线水平，该点可能是谷底（极小值）、山峰（极大值），也可能是类似 $$f(x) = x^3$$ 在原点那样的水平拐点。要区分这几种情况，需要再求一次二阶导数 $$f''(x)$$ 看斜率自身的变化方向：$$f''(x) > 0$$ 时斜率随 $$x$$ 增大而递增、曲线向上弯，对应严格局部极小；$$f''(x) < 0$$ 时曲线向下弯，对应严格局部极大。

推广到 $$n$$ 元函数，满足 $$\nabla f(\mathbf{x}) = \mathbf{0}$$ 的点称为驻点（Stationary Point）。要判断驻点附近曲面的弯曲方向，需要对梯度里的 $$n$$ 个一阶偏导分量 $$\partial f / \partial x_i$$ 各自再对 $$n$$ 个自变量 $$x_j$$ 求一次偏导，一共得到 $$n^2$$ 个二阶偏导数，排成 $$n \times n$$ 的海森矩阵（Hessian Matrix）：

$$
H(\mathbf{x})_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x}) = \frac{\partial}{\partial x_j}\left(\frac{\partial f}{\partial x_i}\right)
$$
{: #eq-hessian-def }

先用[式](#eq-example-f)的 $$f(x_1, x_2) = 2x_1^2 + x_1 x_2 + x_2^2$$ 算一遍。前面已求出它的两个一阶偏导数为 $$\partial f / \partial x_1 = 4x_1 + x_2$$ 和 $$\partial f / \partial x_2 = x_1 + 2x_2$$：把第一个式子分别对 $$x_1, x_2$$ 求偏导，得到第一行 $$H_{11} = 4,\; H_{12} = 1$$；把第二个式子分别对 $$x_1, x_2$$ 求偏导，得到第二行 $$H_{21} = 1,\; H_{22} = 2$$，合起来就是常矩阵 $$H = \begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}$$。可以看到交叉二阶偏导 $$H_{12}$$ 与 $$H_{21}$$ 相等。对一般函数而言，只要各二阶偏导数在 $$\mathbf{x}$$ 附近连续，求导次序就可以交换，因此 $$H_{ij} = H_{ji}$$，海森矩阵一定是一个实对称矩阵。

与一元函数把曲线局部近似成二次抛物线 $$f(x + h) \approx f(x) + f'(x)h + \tfrac{1}{2}f''(x)h^2$$（系数 $$\tfrac{1}{2}$$ 用来抵消 $$h^2$$ 求两次导时乘下来的 $$2$$）对应，多元函数把海森二次型补进[式](#eq-linear-approx-nd)，就得到二阶泰勒展开：

$$
f(\mathbf{x} + \Delta \mathbf{x}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \Delta \mathbf{x} + \frac{1}{2}\Delta \mathbf{x}^\top H(\mathbf{x})\,\Delta \mathbf{x}
$$
{: #eq-taylor-2nd }

在驻点处，一阶项 $$\nabla f(\mathbf{x}) = \mathbf{0}$$ 消失，函数值往周围迈步时上升还是下降，完全由二阶项 $$\tfrac{1}{2}\Delta \mathbf{x}^\top H\,\Delta \mathbf{x}$$ 的正负决定。如果直接把矩阵乘法展开，里面混着交叉项 $$\Delta x_i \Delta x_j$$，很难直接看出符号。因为 $$H$$ 是实对称矩阵，可以套用第三篇的[谱分解](/notes/math-03-eigenvalues-svd/#eq-spectral)把它正交对角化为 $$H = Q \Lambda Q^\top$$（其中 $$Q$$ 是正交矩阵，$$\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_n)$$ 是由实特征值组成的对角矩阵）。把位移向量换到特征向量坐标系下，记 $$\mathbf{z} = Q^\top \Delta \mathbf{x}$$，再利用转置规则 $$(Q^\top \Delta \mathbf{x})^\top = \Delta \mathbf{x}^\top Q$$ 改写二次型：

$$
\frac{1}{2}\Delta \mathbf{x}^\top H\,\Delta \mathbf{x} = \frac{1}{2}\Delta \mathbf{x}^\top Q \Lambda Q^\top \Delta \mathbf{x} = \frac{1}{2}(Q^\top \Delta \mathbf{x})^\top \Lambda (Q^\top \Delta \mathbf{x}) = \frac{1}{2}\mathbf{z}^\top \Lambda \mathbf{z} = \frac{1}{2}\sum_{i=1}^n \lambda_i z_i^2
$$
{: #eq-hessian-quad }

经过这次坐标变换，交叉项全部消去，只剩下各个特征方向上的平方项加权求和。按第二篇[正交矩阵保长性质](/notes/math-02-dot-norm-projection/#eq-ortho-dot)，只要迈出非零位移 $$\Delta \mathbf{x} \ne \mathbf{0}$$，就有 $$\lVert \mathbf{z} \rVert_2 = \lVert \Delta \mathbf{x} \rVert_2 > 0$$，即 $$z_1, \dots, z_n$$ 不全为 $$0$$。因此[式](#eq-hessian-quad)的符号完全取决于特征值 $$\lambda_i$$：

- 所有特征值 $$\lambda_i > 0$$（此时称 $$H$$ 正定）：对任意非零位移，$$\sum_i \lambda_i z_i^2 > 0$$ 恒成立，驻点是严格局部极小值。例如[式](#eq-example-f)的 $$f(x_1, x_2) = 2x_1^2 + x_1 x_2 + x_2^2$$ 在原点处 $$\nabla f(0, 0) = \mathbf{0}$$，上面已算出 $$H = \begin{bmatrix} 4 & 1 \\ 1 & 2 \end{bmatrix}$$。按第三篇的[特征方程](/notes/math-03-eigenvalues-svd/#eq-char-poly)列式 $$(4 - \lambda)(2 - \lambda) - 1 = \lambda^2 - 6\lambda + 7 = 0$$，由求根公式解得 $$\lambda = (6 \pm \sqrt{36 - 28}) / 2 = 3 \pm \sqrt{2}$$（约 $$4.414$$ 和 $$1.586$$），两个特征值均大于 $$0$$，说明原点是严格局部极小值。
- 所有特征值 $$\lambda_i < 0$$（此时称 $$H$$ 负定）：对任意非零位移二次型都小于 $$0$$，朝任何方向迈步函数值都下降，驻点是严格局部极大值。
- 特征值有正有负（此时称 $$H$$ 不定）：沿正特征值对应的特征向量方向移动函数值上升，沿负特征值方向移动函数值下降，地形像马鞍面一样在部分方向上凹、部分方向上凸，称为鞍点（Saddle Point）。看一个最简单的例子 $$s(x_1, x_2) = x_1^2 - x_2^2$$：它的一阶梯度为 $$\nabla s = [2x_1, -2x_2]^\top$$，在原点 $$(0, 0)$$ 处等于 $$\mathbf{0}$$；再求一次偏导得到对角海森矩阵 $$H = \begin{bmatrix} 2 & 0 \\ 0 & -2 \end{bmatrix}$$，对角线元素 $$2$$ 和 $$-2$$ 就是它的两个特征值。在原点附近，若沿 $$x_1$$ 轴走到 $$(t, 0)$$，函数值变为 $$t^2 > 0$$（原点像谷底）；若沿 $$x_2$$ 轴走到 $$(0, t)$$，函数值变为 $$-t^2 < 0$$（原点又像山顶）。

这套二阶分析对大模型训练有两个直接影响。第一，海森矩阵在显存里存不下：一个 80 亿参数的模型，梯度仍然只有 80 亿个数，海森矩阵却有 $$(8 \times 10^9)^2 = 6.4 \times 10^{19}$$ 个元素，远远超出硬件容量，因此大模型训练几乎全靠一阶梯度及其历史统计量。第二，在高维参数空间里遇到一个 $$\nabla \mathcal{L} = \mathbf{0}$$ 的驻点时，要成为局部极小，需要几十亿个特征值全部大于 $$0$$；只要混进少数负特征值，该点就是鞍点，依然存在能让损失继续下降的方向。

## 数值差分检验

手推并实现了一个新算子或自定义损失的梯度后，怎么确认代码里的解析梯度没有写错？工程上常见的检验方法是回到导数定义[式](#eq-deriv-def)，取一个很小的正步长 $$h$$，直接用函数值做差分来近似导数，再和代码输出逐项比对。

最直接的写法是前向差分（Forward Difference），即计算 $$\bigl(f(x + h) - f(x)\bigr) / h$$。为了看清它与真实导数 $$f'(x)$$ 相差多少，把一元函数 $$f(x + h)$$ 在 $$x$$ 处按泰勒公式展开到三阶（系数 $$1/2$$ 和 $$1/6$$ 分别是阶乘倒数 $$1/2!$$ 和 $$1/3!$$）：

$$
f(x + h) = f(x) + f'(x)h + \frac{1}{2}f''(x)h^2 + \frac{1}{6}f'''(x)h^3 + \cdots
$$
{: #eq-taylor-fwd }

把 $$f(x)$$ 移到左边再两边同除以 $$h$$，得到

$$
\frac{f(x + h) - f(x)}{h} = f'(x) + \frac{1}{2}f''(x)h + \frac{1}{6}f'''(x)h^2 + \cdots
$$
{: #eq-fwd-diff }

右边比真实导数多出的主导误差项是 $$\tfrac{1}{2}f''(x)h$$，与步长 $$h$$ 的一次方成正比（记作 $$O(h)$$，即 $$h$$ 缩小到 $$1/100$$，误差大约也缩小到 $$1/100$$）。

要想消掉这个 $$O(h)$$ 误差项，可以把单侧前移改为在 $$x$$ 左右对称各取一点，称为中心差分（Central Difference）。把[式](#eq-taylor-fwd)里的 $$h$$ 替换成 $$-h$$，得到 $$f(x - h) = f(x) - f'(x)h + \tfrac{1}{2}f''(x)h^2 - \tfrac{1}{6}f'''(x)h^3 + \cdots$$。用[式](#eq-taylor-fwd)减去这个式子时，偶次幂项 $$f(x)$$ 和 $$\tfrac{1}{2}f''(x)h^2$$ 符号相同、正好抵消，奇次幂项加倍：

$$
f(x + h) - f(x - h) = 2f'(x)h + \frac{1}{3}f'''(x)h^3 + \cdots
$$

两边同除以 $$2h$$，就得到中心差分公式：

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{1}{6}f'''(x)h^2 + \cdots
$$
{: #eq-cen-diff }

主导截断误差被压到了 $$O(h^2)$$：$$h$$ 缩小到 $$1/100$$，前向差分的误差只缩小到 $$1/100$$，中心差分的误差则会缩小到 $$1/10000$$。

前几节的二次函数三阶导数恒为 $$0$$，中心差分在它上面没有截断误差；这里换一个高阶导数非零的二元函数 $$g(x_1, x_2) = e^{x_1} x_2^2$$ 来实测。先算解析梯度：对 $$x_1$$ 求偏导时 $$x_2^2$$ 是常数、$$(e^{x_1})' = e^{x_1}$$，得 $$\partial g / \partial x_1 = e^{x_1} x_2^2$$；对 $$x_2$$ 求偏导时 $$e^{x_1}$$ 是常数、$$(x_2^2)' = 2x_2$$，得 $$\partial g / \partial x_2 = 2e^{x_1} x_2$$。代入 $$\mathbf{x} = [1, 2]^\top$$，解析梯度为 $$\nabla g(1, 2) = [4e,\; 4e]^\top \approx [10.873127,\; 10.873127]^\top$$。

对多元函数做数值差分时，按偏导定义[式](#eq-partial-def)每次只沿一个坐标轴基向量 $$\mathbf{e}_i$$ 拨动步长 $$h$$（二元时即依次取 $$\mathbf{e}_1 = [1, 0]^\top$$ 和 $$\mathbf{e}_2 = [0, 1]^\top$$），逐个分量算出近似偏导，再与解析梯度计算 L2 距离误差：

```python
import numpy as np

x = np.array([1.0, 2.0])
def g(v):
    return float(np.exp(v[0]) * (v[1] ** 2))

g_true = np.array([np.exp(x[0]) * (x[1] ** 2),
                   2.0 * np.exp(x[0]) * x[1]])

for h in [1e-2, 1e-4, 1e-6, 1e-12]:
    fwd = np.array([(g(x + h * e) - g(x)) / h for e in np.eye(2)])
    cen = np.array([(g(x + h * e) - g(x - h * e)) / (2 * h) for e in np.eye(2)])
    err_f = np.linalg.norm(fwd - g_true)
    err_c = np.linalg.norm(cen - g_true)
    print(f"h={h:.0e}  forward_err={err_f:.2e}  central_err={err_c:.2e}")
```

```text
h=1e-02  forward_err=6.09e-02  central_err=1.81e-04
h=1e-04  forward_err=6.08e-04  central_err=1.81e-08
h=1e-06  forward_err=6.08e-06  central_err=6.95e-10
h=1e-12  forward_err=2.45e-03  central_err=1.92e-03
```

从 $$h = 10^{-2}$$ 到 $$10^{-4}$$，前向差分误差缩小为 $$1/100$$，中心差分误差缩小为 $$1/10000$$，与[式](#eq-fwd-diff)和[式](#eq-cen-diff)推导出的阶数吻合。但继续把 $$h$$ 压到 $$10^{-12}$$ 时，两种差分的误差反而反弹回 $$10^{-3}$$：64 位双精度浮点数（fp64）大约只有 15～17 位有效十进制数字，$$g(x + h)$$ 和 $$g(x - h)$$ 的前十几位完全相同，相减时有效数字大量抵消，剩下的舍入噪声再除以 $$10^{-12}$$ 就被显著放大。工程上做梯度检验时，fp64 下通常取 $$h = 10^{-6}$$ 到 $$10^{-5}$$ 并使用中心差分；第 12 篇讲浮点数误差时会进一步拆解这类有效数字抵消。此外，数值差分每测一个参数至少要做两次前向计算，只能拿小张量做单元测试，无法用于训练包含数亿参数的网络。

## 在大模型里

### 梯度张量的形状与显存占用

标量损失 $$\mathcal{L}$$ 对矩阵参数 $$W \in \mathbb{R}^{m \times n}$$ 的梯度 $$\nabla_W \mathcal{L}$$，定义就是在每个位置 $$(i, j)$$ 填上偏导数 $$\partial \mathcal{L} / \partial W_{ij}$$，因此梯度张量的形状永远与对应的参数张量完全相同。在深度学习框架里，每完成一次反向传播，每个参数张量都会配套存下一份同形状的梯度张量。

以一个 8B（80 亿参数）模型为例，训练中常用的 16 位脑浮点格式 bf16（Brain Float 16）每个数占 2 字节，整套模型权重占约 $$8 \times 10^9 \times 2 \text{ 字节} \approx 16 \text{ GB}$$ 显存；存下一整份 bf16 梯度需要再占 16 GB；如果为了防止小梯度在累加时丢失精度而改用 32 位单精度浮点 fp32（每个数占 4 字节）存放梯度，仅梯度一项就要占用约 32 GB 显存。

### 全局梯度范数与梯度裁剪

设模型共有 $$P$$ 个参数张量 $$\theta_1, \theta_2, \dots, \theta_P$$，把它们各自的梯度张量 $$\nabla_{\theta_p} \mathcal{L}$$ 全部拉平拼成一个超长向量 $$\mathbf{g}$$。求 $$\mathbf{g}$$ 的 L2 范数需要把全模型所有标量梯度的平方加起来再开根号；这等价于先分别算出每个梯度张量内部所有元素的平方和（即它的 Frobenius 范数的平方 $$\lVert \nabla_{\theta_p} \mathcal{L} \rVert_F^2$$），把所有张量的结果相加后再开一次根号：

$$
\lVert \mathbf{g} \rVert_2 = \sqrt{\sum_{p=1}^{P} \lVert \nabla_{\theta_p} \mathcal{L} \rVert_F^2}
$$
{: #eq-grad-norm }

训练日志里每一步打印的 `grad_norm` 就是[式](#eq-grad-norm)的值，用来监控当前位置损失曲面的陡峭程度。训练过程中偶尔会遇到异常样本或数值尖峰，使 $$\lVert \mathbf{g} \rVert_2$$ 突然升高几十倍；如果直接按这一步的梯度更新，参数会发生剧烈偏移，导致训练发散。

标准防护做法是按模长裁剪梯度（Gradient Clipping）：预先设定上限阈值 $$c$$（大模型预训练常取 $$c = 1.0$$），当 $$\lVert \mathbf{g} \rVert_2 > c$$ 时，把全模型所有参数的梯度统一乘上缩放系数 $$c / \lVert \mathbf{g} \rVert_2$$，得到裁剪后的梯度 $$\tilde{\mathbf{g}} = (c / \lVert \mathbf{g} \rVert_2)\,\mathbf{g}$$。此时新梯度的总模长为 $$\lVert \tilde{\mathbf{g}} \rVert_2 = (c / \lVert \mathbf{g} \rVert_2)\lVert \mathbf{g} \rVert_2 = c$$。对照第二篇的[向量归一化](/notes/math-02-dot-norm-projection/#eq-norm-unit)，这一步等价于先把 $$\mathbf{g}$$ 除以自身长度变成单位向量 $$\mathbf{g} / \lVert \mathbf{g} \rVert_2$$，再乘上目标长度 $$c$$，各参数梯度之间的相对比例不变，下降方向完全保持原样。

### L2 与 L1 正则化的梯度差异

训练时为了防止参数无限制变大或促使部分特征保持稀疏，常在原损失 $$\mathcal{L}(\mathbf{w})$$ 后面附加一项随权重大小增长的惩罚项 $$R(\mathbf{w})$$，总损失变为 $$\tilde{\mathcal{L}}(\mathbf{w}) = \mathcal{L}(\mathbf{w}) + R(\mathbf{w})$$，这种做法称为正则化（Regularization）。由于[参数沿负梯度方向更新](#ref-grad-descent-dir)，惩罚项每一步会对权重额外施加一项 $$-\nabla_{\mathbf{w}} R(\mathbf{w})$$ 的回拉量。利用前面的求导结果，可以看出 L2 和 L1 两种惩罚的回拉行为有什么不同：

- L2 惩罚取 $$R_{\text{L2}}(\mathbf{w}) = \dfrac{\lambda}{2}\lVert \mathbf{w} \rVert_2^2 = \dfrac{\lambda}{2}\sum_i w_i^2$$（系数 $$\lambda > 0$$ 控制惩罚强度，前面的 $$1/2$$ 用来与求导乘下来的 $$2$$ 约掉）。套用[式](#eq-grad-l2)，它对 $$\mathbf{w}$$ 的梯度为 $$\nabla_{\mathbf{w}} R_{\text{L2}}(\mathbf{w}) = \tfrac{\lambda}{2} \cdot 2\mathbf{w} = \lambda \mathbf{w}$$，对应负梯度方向上的回拉项为 $$-\lambda \mathbf{w}$$：当 $$w_i > 0$$ 时往负方向减，当 $$w_i < 0$$ 时往正方向加，始终把 $$w_i$$ 往 $$0$$ 拉。但回拉幅度 $$\lambda \lvert w_i \rvert$$ 与当前数值成正比，当 $$w_i$$ 接近 $$0$$ 时回拉幅度也跟着趋近于 $$0$$，因此 L2 惩罚会让权重整体缩小、分布更均匀，很少把权重压成精确的 $$0$$。
- L1 惩罚取 $$R_{\text{L1}}(\mathbf{w}) = \lambda \lVert \mathbf{w} \rVert_1 = \lambda \sum_i \lvert w_i \rvert$$（其中 L1 范数 $$\lVert \mathbf{w} \rVert_1$$ 为各分量绝对值之和）。对单个分量 $$w_i$$ 求偏导：当 $$w_i > 0$$ 时 $$\lvert w_i \rvert = w_i$$，导数为 $$+1$$；当 $$w_i < 0$$ 时 $$\lvert w_i \rvert = -w_i$$，导数为 $$-1$$（合写为符号函数 $$\mathrm{sign}(w_i)$$；在 $$w_i = 0$$ 处不可导，次梯度区间为 $$[-1, 1]$$）。乘上系数 $$\lambda$$ 后，负梯度方向上的回拉项在 $$w_i > 0$$ 时恒为 $$-\lambda$$，在 $$w_i < 0$$ 时恒为 $$+\lambda$$。无论一个权重或特征激活已经缩到 $$1$$ 还是 $$0.0001$$，往 $$0$$ 推的幅度始终保持常数 $$\lambda$$，因此能把大量微弱分量压缩到精确的 $$0$$。后续可解释性系列介绍稀疏自编码器（Sparse Autoencoder，一种通过稀疏约束拆解模型内部特征的模块）时，正是靠这项 L1 惩罚促使大量候选特征在单次输入下只有少数处于非零激活状态。

下表汇总了本篇推导过的常用函数导数与向量梯度：

| 函数 $$f$$ | 自变量形状 | 导数或梯度表达式 | 结果形状 | 备注 |
| --- | --- | --- | --- | --- |
| $$\mathrm{ReLU}(x) = \max(0, x)$$ | 标量 $$x$$ | $$x > 0$$ 时为 $$1$$，$$x < 0$$ 时为 $$0$$ | 标量 | $$x = 0$$ 处框架约定取 $$0$$ |
| $$\sigma(x) = 1 / (1 + e^{-x})$$ | 标量 $$x$$ | $$\sigma(x)\bigl(1 - \sigma(x)\bigr)$$ | 标量 | 最大值为 $$0.25$$，两端饱和趋于 $$0$$ |
| $$\mathrm{SiLU}(x) = x\,\sigma(x)$$ | 标量 $$x$$ | $$\sigma(x) + x\,\sigma(x)\bigl(1 - \sigma(x)\bigr)$$ | 标量 | 处处光滑，$$x \approx -1.28$$ 处导数为 $$0$$ |
| $$\mathbf{a}^\top \mathbf{x}$$ | $$\mathbf{x} \in \mathbb{R}^n$$ | $$\mathbf{a}$$ | $$\mathbb{R}^n$$ | 线性点积对向量的梯度 |
| $$\lVert \mathbf{x} \rVert_2^2 = \mathbf{x}^\top \mathbf{x}$$ | $$\mathbf{x} \in \mathbb{R}^n$$ | $$2\mathbf{x}$$ | $$\mathbb{R}^n$$ | L2 惩罚项梯度的来源 |
| $$\mathbf{x}^\top A \mathbf{x}$$ | $$\mathbf{x} \in \mathbb{R}^n$$ | $$(A + A^\top)\mathbf{x}$$ | $$\mathbb{R}^n$$ | $$A$$ 对称时简化为 $$2A\mathbf{x}$$ |
| $$\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert$$ | $$\mathbf{x} \in \mathbb{R}^n$$ | $$x_i \ne 0$$ 时取 $$\mathrm{sign}(x_i)$$（正 $$+1$$ 负 $$-1$$） | $$\mathbb{R}^n$$ | 恒定回拉产生稀疏零解 |

## 参考资料

- Marc Peter Deisenroth、A. Aldo Faisal、Cheng Soon Ong，[Mathematics for Machine Learning](https://mml-book.github.io/)，Cambridge University Press，2020，第 5 章 Vector Calculus：5.1 Differentiation of Univariate Functions、5.2 Partial Differentiation and Gradients、5.7 Higher-Order Derivatives。
- Ian Goodfellow、Yoshua Bengio、Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/)，MIT Press，2016，第 4.3 节 Gradient-Based Optimization。
- Gilbert Strang，[Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-online-textbook-spring-2005/)，Wellesley-Cambridge Press，第 13 章 Partial Derivatives（偏导数、切平面、方向导数与梯度）。
- Prajit Ramachandran、Barret Zoph、Quoc V. Le，[Searching for Activation Functions](https://arxiv.org/abs/1710.05941)，arXiv 2017（Swish / SiLU 激活函数及其导数性质）。
