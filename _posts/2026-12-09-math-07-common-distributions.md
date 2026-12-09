---
title: "大模型的数学基础（七）：常见分布"
description: "区分离散概率质量与连续概率密度，依次推导伯努利分布、二项分布、分类分布与 Softmax、连续均匀分布及高斯分布，并落到大模型解码里的温度缩放、Top-k / Top-p 核采样与权重高斯初始化。"
date: 2026-12-09 15:38:00 +0800
tags: [数学, 概率统计]
math: true
series: math
series_order: 7
---

上一篇用一张 $$2 \times 3$$ 频数表推演了联合概率、边缘概率与条件概率，表里的 $$6$$ 个数字是逐格统计填进去的。一旦随机变量的可能取值多到几万甚至十几万个（例如大语言模型词表里有 $$V = 151936$$ 个候选词元），或者取值本身就是连续变化的实数（例如新建神经网络时填入权重矩阵的初始浮点数），就无法再靠手工列表逐个指定概率，而需要用带有少量参数的函数公式统一刻画所有取值的概率规律。这类函数规律统称为概率分布（Probability Distribution）。

按随机变量取值的形态，概率分布分为离散型与连续型两类，两者在“单点是否有非零概率”上有根本差异。下面先厘清离散概率质量与连续概率密度的关系，再依次推导机器学习中最常用的五种基础分布（伯努利分布、二项分布、分类分布、均匀分布与高斯分布），最后看它们如何直接决定大模型的词元采样策略与权重初始化尺度。

## 质量函数、密度函数与累积分布

离散随机变量的概率写法符合日常直觉：掷一枚均匀六面骰子，点数 $$X \in \{1, 2, 3, 4, 5, 6\}$$ 取每个整数的概率都是 $$P(X = k) = 1 / 6$$，六个单点概率加起来等于 $$1$$。

如果换成连续区间，在 $$[0, 1]$$ 上不带任何偏向地随机取一个实数 $$X$$，问“恰好取中 $$X = 0.5$$ 这个精确单点的概率 $$P(X = 0.5)$$ 是多少”？区间 $$[0, 1]$$ 内有无穷多个实数，且由于没有任何偏向，每个点被取中的概率 $$c$$ 应当相等。假设 $$c > 0$$，无论 $$c$$ 多么微小，总能在 $$[0, 1]$$ 里挑出互不相同的 $$N > 1 / c$$ 个点；这些单点事件两两互斥，按上一篇的[互斥可加性公理](/notes/math-06-probability-basics/#eq-prob-axioms)，它们并集的概率为 $$N c > 1$$，违背总概率不超过 $$1$$ 的要求。因此，连续随机变量落在任意单个精确数值上的概率只能等于零，即 $$P(X = x) = 0$$。

单点概率全是 $$0$$，怎样刻画连续变量在哪些位置更密集、在哪些位置更稀疏？改问变量落入一段小区间 $$[x, x + \Delta x]$$ 的概率。这与物理学里计算一根粗细不均细杆的质量同理：单个几何截点没有长度，质量为 $$0$$；但每个位置都有“单位长度的质量”（线密度），用局部密度乘以小段长度 $$\Delta x$$ 就能算出该小段的质量。概率论据此分别用两套函数描述离散与连续变量：

1. 概率质量函数（Probability Mass Function，简称 PMF）：用于离散随机变量 $$X$$（取值集合记作 $$\mathcal{X}$$），给出每个离散取值的单点概率 $$p(x) = P(X = x)$$，满足非负与求和归一：

   $$
   p(x) \ge 0, \qquad \sum_{x \in \mathcal{X}} p(x) = 1
   $$
   {: #eq-pmf-def }

2. 概率密度函数（Probability Density Function，简称 PDF）：用于连续随机变量 $$X$$，记作 $$f(x)$$。$$f(x)$$ 本身表示 $$x$$ 附近单位区间长度所含的概率集中程度：当宽度 $$\Delta x$$ 很小时，$$P(x \le X \le x + \Delta x) \approx f(x)\,\Delta x$$。对任意区间 $$[a, b]$$，把小段面积累加起来取极限（定积分），曲线 $$f(x)$$ 在 $$[a, b]$$ 下方围成的面积才是落入该区间的概率：

   $$
   P(a \le X \le b) = \int_{a}^{b} f(x)\,\mathrm{d}x, \qquad f(x) \ge 0, \qquad \int_{-\infty}^{+\infty} f(x)\,\mathrm{d}x = 1
   $$
   {: #eq-pdf-def }

理解概率密度 $$f(x)$$ 时有两个常见误区需要留意。第一，单点 $$x$$ 可以看作上下限重合的退化区间 $$[x, x]$$，宽度为零，积分 $$\int_x^x f(t)\,\mathrm{d}t = 0$$，与前面的推导一致；也正因为边界单点概率为零，连续分布写 $$P(a \le X \le b)$$ 与 $$P(a < X < b)$$ 数值完全相同。第二，<span id="ref-pdf-gt1">受限于 $$1$$ 的是整条曲线下方的总面积，密度函数在局部位置的峰值 $$f(x)$$ 完全可以大于 $$1$$。</span>例如某变量只在窄区间 $$[0, 0.2]$$ 内均匀取值，矩形底边宽只有 $$0.2$$，为使矩形面积 $$\text{宽} \times \text{高} = 1$$，密度高度就必须等于 $$f(x) = 5 > 1$$；它乘上不超过 $$0.2$$ 的子区间宽度后，算出的概率依然不超过 $$1$$。

不论离散还是连续，都可以统一定义“随机变量取值不超过 $$x$$ 的累计概率”，称为累积分布函数（Cumulative Distribution Function，简称 CDF），记作 $$F(x) = P(X \le x)$$。当 $$x \to -\infty$$ 时 $$F(x) \to 0$$，当 $$x \to +\infty$$ 时 $$F(x) \to 1$$，且 $$F(x)$$ 随 $$x$$ 单调不减。在连续情形下 $$F(x) = \int_{-\infty}^x f(t)\,\mathrm{d}t$$，对照微积分基本定理与第四篇的[导数定义](/notes/math-04-derivatives-gradients/#eq-deriv-def)，密度函数 $$f(x)$$ 正是累积分布函数 $$F(x)$$ 的导数，而任意半开区间 $$(a, b]$$ 的概率等于两端累积值之差：

$$
\begin{aligned}
F(x) = P(X \le x) &= \int_{-\infty}^{x} f(t)\,\mathrm{d}t, \\
f(x) = F'(x), \qquad P(a < X \le b) &= F(b) - F(a)
\end{aligned}
$$
{: #eq-cdf-def }

## 伯努利分布与二项分布

先从取值最简单的离散随机变量看起。一次试验只有两种互斥结果（例如模型回答一道评测题是对还是错、一条回复是否通过安全审核），把关注的结果记为 $$1$$，另一种记为 $$0$$。

设取 $$1$$ 的概率为参数 $$p \in [0, 1]$$，由上一篇的[补事件公式](/notes/math-06-probability-basics/#eq-complement)，取 $$0$$ 的概率就是 $$1 - p$$。这种单次二值分布称为伯努利分布（Bernoulli Distribution），记作 $$X \sim \mathrm{Bernoulli}(p)$$（符号 $$\sim$$ 读作“服从于”）。为了后续对参数求导（例如第九篇推导二分类损失）时不必分成 $$x = 1$$ 和 $$x = 0$$ 两行讨论，利用零次幂性质 $$a^0 = 1$$，可以把两个分支合并成一个乘幂公式：

$$
P(X = x) = p^x (1 - p)^{1 - x}, \qquad x \in \{0, 1\}
$$
{: #eq-bernoulli }

把两个可能取值分别代进去核对：当 $$x = 1$$ 时，$$p^1 (1 - p)^0 = p$$；当 $$x = 0$$ 时，$$p^0 (1 - p)^1 = 1 - p$$，与分段写法一致。二分类神经网络最后一层通常输出一个无约束实数 $$z \in (-\infty, +\infty)$$（称为对数几率，Logit），要想用它参数化伯努利分布，就需要把实轴映射到 $$[0, 1]$$ 区间，第四篇介绍的[Sigmoid 函数](/notes/math-04-derivatives-gradients/#eq-sigmoid-deriv) $$p = \sigma(z) = 1 / (1 + e^{-z})$$ 承担的正是这一角色。

把单次试验推广到 $$n$$ 次独立重复试验：假设让代码大模型在温度采样下对同一道编程题独立生成 $$n = 8$$ 份解答，每份解答单次通过单元测试的概率都是 $$p = 0.6$$，记 $$S_8 \in \{0, 1, \dots, 8\}$$ 为最终通过测试的份数。怎样求恰好通过 $$k$$ 份（例如 $$k = 5$$）的概率 $$P(S_n = k)$$？分三步推算：

1. 先看某一条指定顺序的通过记录，例如前 $$k$$ 次通过、后 $$n - k$$ 次失败（即序列前 $$k$$ 位为 $$1$$、后 $$n - k$$ 位为 $$0$$）。由于 $$n$$ 次生成相互独立，按上一篇的[独立事件乘积规则](/notes/math-06-probability-basics/#eq-indep)，这条特定序列出现的概率是 $$k$$ 个 $$p$$ 与 $$n - k$$ 个 $$1 - p$$ 相乘，等于 $$p^k (1 - p)^{n - k}$$。事实上，只要某条记录里恰好含有 $$k$$ 个 $$1$$ 和 $$n - k$$ 个 $$0$$，无论 $$1$$ 排在哪些位置，乘法交换律保证该记录的概率都等于 $$p^k (1 - p)^{n - k}$$。
2. 再数一共有多少条这样互不相同的记录：在总共 $$n$$ 个位置里选出 $$k$$ 个位置放 $$1$$（其余位置自动放 $$0$$），不同的选法总数是组合数 $$\binom{n}{k} = \dfrac{n!}{k!(n - k)!}$$（其中阶乘 $$n! = 1 \times 2 \times \cdots \times n$$，约定 $$0! = 1$$）。例如 $$n = 8,\; k = 5$$ 时共有 $$\binom{8}{5} = \dfrac{8 \times 7 \times 6}{3 \times 2 \times 1} = 56$$ 条不同顺序的记录。
3. 这 $$\binom{n}{k}$$ 条记录代表两两互斥的具体事件，且每条概率同为 $$p^k (1 - p)^{n - k}$$，把它们相加就得到二项分布（Binomial Distribution）$$S_n \sim \mathrm{Binomial}(n, p)$$ 的概率质量函数：

$$
P(S_n = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k \in \{0, 1, \dots, n\}
$$
{: #eq-binomial }

借助代数学里的二项式展开定理 $$(a + b)^n = \sum_{k=0}^n \binom{n}{k} a^k b^{n-k}$$（“二项分布”便由此得名），令 $$a = p,\; b = 1 - p$$，立刻核对出所有 $$k$$ 的概率之和为 $$(p + 1 - p)^n = 1^n = 1$$。代入刚才的 $$n = 8,\; p = 0.6,\; k = 5$$，算得 $$P(S_8 = 5) = 56 \times 0.6^5 \times 0.4^3 = 56 \times 0.07776 \times 0.064 \approx 0.2787$$（完整 $$9$$ 根概率立柱及对应的阶梯形累积分布见下图 1）。代码生成评测指标 `pass@8`（抽样 $$8$$ 次至少有 $$1$$ 次通过测试的概率）正是事件 $$\{S_8 \ge 1\}$$，用补事件公式排除全败项 $$k = 0$$ 即可算出：$$1 - P(S_8 = 0) = 1 - 0.4^8 = 1 - 0.00065536 \approx 0.9993$$。

{% include figure.html src="/assets/images/math-07-common-distributions/01-binomial-pmf.svg" alt="左侧柱状图展示二项分布 Binomial(8, 0.6) 在 k=0 到 8 的单点概率质量且在 k=5 处最高为 0.279，右侧阶梯折线展示对应的累积分布函数 F(k) 每经过整数 k 向上跃升 p(k) 直至 1.000" caption="图 1：二项分布 Binomial(8, 0.6) 的概率质量函数 PMF（左）与阶梯形累积分布函数 CDF（右）" %}

## 分类分布与 Softmax

伯努利分布每次只能在两个结果里二选一，而语言模型每生成一个词元，都要在包含 $$K$$ 个候选词的词表里做一次“$$K$$ 选一”。把单次二值分布推广到单次 $$K$$ 值分布，就是分类分布（Categorical Distribution，也称范畴分布；若独立重复抽样 $$n$$ 次统计每个类别各自出现的次数，则推广为多项分布 Multinomial Distribution）。

设参数向量 $$\mathbf{p} = [p_1, p_2, \dots, p_K]^\top$$ 满足 $$p_k \ge 0$$ 且 $$\sum_{k=1}^K p_k = 1$$，随机变量 $$X \in \{1, \dots, K\}$$ 取第 $$k$$ 类的概率为 $$P(X = k) = p_k$$。在机器学习推导里，常把第 $$k$$ 类编码为第 $$k$$ 个分量为 $$1$$、其余 $$K - 1$$ 个分量全为 $$0$$ 的独热向量（One-Hot Vector）$$\mathbf{y} = [y_1, \dots, y_K]^\top \in \{0, 1\}^K$$（满足 $$\sum_{k=1}^K y_k = 1$$）。沿用伯努利分布[式](#eq-bernoulli)的零次幂技巧，可以把 $$P(\mathbf{y} \mid \mathbf{p})$$ 写成紧凑的连乘式（所有 $$y_j = 0$$ 的项变成 $$p_j^0 = 1$$，唯独真实类别位置 $$y_k = 1$$ 留下 $$p_k^1 = p_k$$）：

$$
P(\mathbf{y} \mid \mathbf{p}) = \prod_{k=1}^{K} p_k^{y_k}
$$
{: #eq-categorical }

大语言模型最后一层线性投影（LM Head）输出的并不是现成的概率向量 $$\mathbf{p}$$，而是一组未受约束的实数打分向量 $$\mathbf{z} = [z_1, z_2, \dots, z_K]^\top \in \mathbb{R}^K$$（统称 Logits），分量可正可负，加和也不等于 $$1$$。怎样把任意实数向量 $$\mathbf{z}$$ 转换成满足概率公理的分类分布参数 $$\mathbf{p}$$，同时保持原始打分的大小排序（$$z_i > z_j$$ 时 $$p_i > p_j$$）且处处平滑可导？

Softmax（归一化指数函数）分两步完成这个转换：

1. 对每个实数打分取自然指数 $$e^{z_k}$$。因为指数函数 $$e^x$$ 在整条实轴上严格单调递增且取值恒正，这一步把 $$(-\infty, +\infty)$$ 上的正负打分全部映射到正半轴 $$(0, +\infty)$$ 上，消除了负号；
2. 计算所有正指数的总和 $$Z = \sum_{j=1}^K e^{z_j}$$ 并除到分母上，使归一化后的各项之和严格等于 $$1$$：

$$
p_k = \mathrm{Softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1, \dots, K
$$
{: #eq-softmax }

拿 $$3$$ 个候选词的打分 $$\mathbf{z} = [2.0, 1.0, -1.0]^\top$$ 手算一遍：先算指数 $$e^{2.0} \approx 7.3891$$、$$e^{1.0} \approx 2.7183$$、$$e^{-1.0} \approx 0.3679$$，三项相加得分母 $$Z \approx 10.4752$$；各自除以 $$Z$$ 得到分类分布 $$\mathbf{p} \approx [0.7054, 0.2595, 0.0351]^\top$$。可以看到，指数映射会把原始打分之间的差值转化成概率的倍数比 $$p_i / p_j = e^{z_i - z_j}$$：第 $$1$$ 项比第 $$2$$ 项打分高 $$1.0$$，概率就是后者的 $$e^1 \approx 2.718$$ 倍。

实际写代码实现[式](#eq-softmax)时有一个必须处理的数值陷阱：若某个打分 $$z_k = 100$$，$$e^{100} \approx 2.69 \times 10^{43}$$ 会直接超出单精度浮点数 `float32` 的上界（约 $$3.4 \times 10^{38}$$），算出 `inf / inf = nan`（上溢错误）。观察给所有打分同时减去任意同一个常数 $$c \in \mathbb{R}$$ 会发生什么：利用指数法则 $$e^{z_k - c} = e^{-c} e^{z_k}$$ 把公因式 $$e^{-c}$$ 提出来，分子与分母中的 $$e^{-c}$$ 正好约掉：

$$
\frac{e^{z_k - c}}{\sum_{j=1}^{K} e^{z_j - c}} = \frac{e^{-c} e^{z_k}}{e^{-c} \sum_{j=1}^{K} e^{z_j}} = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} = \mathrm{Softmax}(\mathbf{z})_k
$$
{: #eq-softmax-shift }

这说明 Softmax 具有平移不变性：给整个向量 $$\mathbf{z}$$ 加上或减去同一个常数，输出的分类分布丝毫不变。工程实现时固定取 $$c = \max_{j} z_j$$（当前向量的最大打分），平移后最大的指数项恒为 $$e^0 = 1$$，其余指数项全部落在 $$(0, 1]$$ 内，分母必在 $$[1, K]$$ 之间，从根本上消除了指数上溢。

## 均匀分布与高斯分布

转向连续随机变量，先看最简单的基准模型。如果连续变量 $$X$$ 只落在有限闭区间 $$[a, b]$$（$$a < b$$）内，且在区间内部没有任何偏好（密度函数保持同一个常数 $$c$$），由总面积归一[式](#eq-pdf-def)有 $$\int_a^b c\,\mathrm{d}x = c(b - a) = 1$$，解得常数密度 $$c = \dfrac{1}{b - a}$$。这种分布称为连续均匀分布（Uniform Distribution），记作 $$X \sim \mathcal{U}(a, b)$$，其密度函数与区间内的累积分布函数分别为

$$
f(x) = \begin{cases} \dfrac{1}{b - a}, & a \le x \le b \\[6pt] 0, & \text{其他} \end{cases}, \qquad F(x) = \frac{x - a}{b - a} \quad (a \le x \le b)
$$
{: #eq-uniform }

标准均匀分布 $$U \sim \mathcal{U}(0, 1)$$ 是计算机生成其它随机抽样的起点。例如上一节已经用 Softmax 算出了分类分布 $$\mathbf{p} = [p_1, \dots, p_K]^\top$$，程序怎样真正按 $$\mathbf{p}$$ 的比例随机抽一个类别出来？把单位区间 $$[0, 1)$$ 按累积和 $$C_k = \sum_{j=1}^k p_j$$（约定 $$C_0 = 0$$）首尾相接切成 $$K$$ 段互不重叠的子区间，第 $$k$$ 类占据子区间 $$[C_{k-1}, C_k)$$，宽度恰为 $$C_k - C_{k-1} = p_k$$。由[式](#eq-uniform)，均匀随机数 $$u \sim \mathcal{U}(0, 1)$$ 落入子区间 $$[C_{k-1}, C_k)$$ 的概率正好等于该段的长度 $$p_k$$。因此只需抽一个 $$u \in [0, 1)$$，查找第一个满足 $$C_k > u$$ 的下标 $$k$$（见本节下方图 2 左侧，以上一节手算的三分类分布 $$\mathbf{p} \approx [0.7054, 0.2595, 0.0351]^\top$$ 为例），抽中第 $$k$$ 类的概率就严格等于 $$p_k$$。这套借助 $$[0, 1)$$ 均匀随机数反查累积分布的抽样方法称为逆变换采样（Inverse Transform Sampling）。

自然界测量误差与神经网络参数初始化最常用的是呈钟形对称的高斯分布（Gaussian Distribution，又称正态分布 Normal Distribution）。先从中心在 $$0$$、尺度为 $$1$$ 的最简核函数 $$\exp(-z^2 / 2)$$ 看它的形状：指数上的负平方项 $$-z^2 / 2$$ 保证了曲线关于 $$z = 0$$ 左右对称，在 $$z = 0$$ 处达到峰值，向两侧偏离时衰减极快但始终大于零。微积分中的高斯积分公式给出整条曲线下方的面积为 $$\int_{-\infty}^{+\infty} e^{-z^2 / 2}\,\mathrm{d}z = \sqrt{2\pi}$$，除以这个常数即得标准正态分布 $$\mathcal{N}(0, 1)$$ 的密度函数 $$\phi(z) = \dfrac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$$。

要把钟形曲线的对称中心平移到任意实数 $$\mu \in \mathbb{R}$$（位置参数），并把横向扩散宽度缩放为正数 $$\sigma > 0$$（尺度参数，$$\sigma^2$$ 在下一篇定义为方差），只需把标准变量 $$Z \sim \mathcal{N}(0, 1)$$ 做线性变换 $$X = \mu + \sigma Z$$。反解出 $$z = (x - \mu) / \sigma$$，注意把横轴拉宽 $$\sigma$$ 倍时（$$\mathrm{d}x = \sigma\,\mathrm{d}z$$），为使曲线下方总面积保持为 $$1$$，纵向密度高度必须同步除以 $$\sigma$$：

$$
P(a \le X \le b) = \int_{(a-\mu)/\sigma}^{(b-\mu)/\sigma} \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}\,\mathrm{d}z = \int_{a}^{b} \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)\mathrm{d}x
$$

积分号里面的被积函数就是一般一元高斯分布 $$X \sim \mathcal{N}(\mu, \sigma^2)$$ 的概率密度函数：

$$
f(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$
{: #eq-gaussian-1d }

对照下图 2 右侧的两条高斯曲线可以看到两个参数的作用：$$\mu$$ 平移钟形峰值的位置；$$\sigma$$ 越小，数据越集中，曲线越窄越高（当 $$\sigma = 0.35$$ 时，中心峰值 $$f(\mu) = \dfrac{1}{\sqrt{2\pi} \times 0.35} \approx 1.14 > 1$$，印证了前文[密度峰值可以大于 1](#ref-pdf-gt1) 的结论）。如果问 $$X$$ 落在“中心左右各偏离 $$k$$ 个 $$\sigma$$”的对称区间 $$[\mu - k\sigma,\, \mu + k\sigma]$$ 内的概率，把 $$a = \mu - k\sigma$$、$$b = \mu + k\sigma$$ 代入上面的换元积分，积分下限变成 $$\dfrac{(\mu - k\sigma) - \mu}{\sigma} = -k$$，上限变成 $$\dfrac{(\mu + k\sigma) - \mu}{\sigma} = +k$$，参数 $$\mu$$ 和 $$\sigma$$ 在上下限里同时抵消，结果恒等于标准正态分布在 $$[-k, k]$$ 上的固定面积：

$$
P(\mu - k\sigma \le X \le \mu + k\sigma) = \int_{-k}^{k} \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}\,\mathrm{d}z
$$

数值积分算出 $$k = 1, 2, 3$$ 时该面积分别约为 $$68.27\%$$、$$95.45\%$$ 和 $$99.73\%$$（偏离中心超过 $$3\sigma$$ 的两侧尾部合起来仅占约 $$0.27\%$$）。也就是说，无论是图 2 右侧的宽曲线 $$\mathcal{N}(0, 1^2)$$ 在 $$[-1, 1]$$ 上，还是窄曲线 $$\mathcal{N}(1.4, 0.35^2)$$ 在 $$[1.05, 1.75]$$ 上，各自“中心 $$\pm 1\sigma$$”围出的面积占比都是 $$68.27\%$$。

{% include figure.html src="/assets/images/math-07-common-distributions/02-uniform-gaussian.svg" alt="左侧展示标准均匀分布 U(0,1) 按三分类累积和切分 [0,1) 并用 u=0.82 抽中第 2 类，右侧曲线对比标准正态 N(0,1) 在 [-1,1] 的面积 0.683 与窄正态 N(1.4,0.35²) 超过 1 的峰值密度 1.14" caption="图 2：标准均匀分布 U(0, 1) 的逆变换区间抽样（左），以及连续高斯分布的区间面积概率与超 1 密度峰值（右）" %}

刚才换元用到的生成关系 $$X = \mu + \sigma Z$$（其中 $$Z \sim \mathcal{N}(0, 1)$$）在深度学习训练里还能解决“穿过随机抽样层传梯度”的难题。有些生成式神经网络（例如变分自编码器 Variational Autoencoder，简称 VAE）的中间层不直接输出确定向量，而是由前一层算出高斯分布参数 $$\mu$$ 和 $$\sigma$$，从中随机抽一个样本 $$x \sim \mathcal{N}(\mu, \sigma^2)$$ 送入后续层计算损失 $$\mathcal{L}(x)$$。如果程序直接调用黑盒随机数发生器由 $$(\mu, \sigma)$$ 产出 $$x$$，由于随机抽样动作不是关于 $$\mu, \sigma$$ 的初等代数式，第五篇的[链式法则反向传播](/notes/math-05-chain-rule-matrix-calculus/#eq-chain-1d)走到这里就无法对 $$\mu$$ 和 $$\sigma$$ 求偏导。改写成 $$x = \mu + \sigma z$$ 后，先把随机源剥离到旁路：从不含任何待训练参数的固定标准正态分布 $$\mathcal{N}(0, 1)$$ 里抽一个随机数 $$z$$（抽定后对本步前向与反向计算就是一个普通已知常数，例如 $$z = 0.5$$），主干计算图里只做普通乘加 $$x = \mu + \sigma z$$。此时 $$x$$ 对两个分布参数的偏导数直接就是 $$\partial x / \partial \mu = 1$$ 和 $$\partial x / \partial \sigma = z$$，上游梯度 $$\partial \mathcal{L} / \partial x$$ 可以顺畅传回前一层。这种把无参数随机噪声抽到旁路、让分布参数留在可导算式里的改写法，称为重参数化技巧（Reparameterization Trick）。

## 在大模型里

### 温度缩放与 Top-k、Top-p 核采样

推理部署时如果直接从原始 $$\mathrm{Softmax}(\mathbf{z})$$ 分布随机抽样，往往面临两难：一方面某些需要严谨回答的代码或数学场景嫌分布不够集中，另一方面 $$V = 151936$$ 个词元里成千上万个无关生僻词各自带着 $$10^{-6}$$ 量级的微小尾部概率，加起来仍有百分之几的概率抽中离谱错词。实际解码器会依次用温度参数和截断重归一化改造这个分类分布。

先做温度缩放（Temperature Scaling）：把打分向量 $$\mathbf{z}$$ 除以正实数温度 $$\tau > 0$$（接口参数名通常写作 `temperature`，这里记作 $$\tau$$ 以区分序列长度 $$T$$）后再送入 Softmax：

$$
p_k(\tau) = \frac{\exp(z_k / \tau)}{\sum_{j=1}^{V} \exp(z_j / \tau)}
$$
{: #eq-softmax-temp }

任取两个候选词 $$i, j$$（设 $$z_i > z_j$$），它们的概率比值为 $$\dfrac{p_i(\tau)}{p_j(\tau)} = \exp\!\left(\dfrac{z_i - z_j}{\tau}\right)$$：

- 低温（$$0 < \tau < 1$$，如 $$\tau = 0.4$$）：分母 $$\tau$$ 放大了打分差距 $$z_i - z_j$$，头部高分词的概率占比大幅上升，分布变尖锐；当 $$\tau \to 0^+$$ 时最高分词概率趋近 $$1$$，退化为确定性的贪心解码。
- 高温（$$\tau > 1$$，如 $$\tau = 2.5$$）：分母 $$\tau$$ 压缩了打分差距，低分词获得更多机会，分布变平缓；当 $$\tau \to +\infty$$ 时所有 $$z_k / \tau \to 0$$，退化为整个词表上的离散均匀分布 $$p_k = 1 / V$$。

接着切掉不合理的低概率长尾。Top-$$k$$ 采样固定只保留概率最高的前 $$k$$ 个词元；但固定 $$k$$ 难以兼顾不同语境：有时答案唯一（前 $$1$$ 个词已占 $$95\%$$，硬留 $$k = 50$$ 会混入 $$49$$ 个干扰词），有时开放续写（前 $$100$$ 个词都很通顺，只留 $$k = 10$$ 又太死板）。Holtzman 等人在 2020 年提出的 Top-$$p$$ 核采样（Nucleus Sampling）改为按累积概率动态截断：先把词元按概率从高到低排成 $$p_{(1)} \ge p_{(2)} \ge \cdots \ge p_{(V)}$$，找出累积和刚达到阈值 $$p$$（如 $$p = 0.90$$）的最短前缀指标集 $$S_p$$，把集合外的尾部概率全部清零，最后按上一篇的[条件概率重归一化](/notes/math-06-probability-basics/#eq-cond-prob)同除以保留项概率总和，恢复成合法的分类分布：

$$
\tilde{p}_i = \begin{cases} \dfrac{p_i}{\sum_{j \in S_p} p_j}, & i \in S_p \\[6pt] 0, & i \notin S_p \end{cases}
$$
{: #eq-top-p-renorm }

{% include figure.html src="/assets/images/math-07-common-distributions/03-softmax-temperature-topp.svg" alt="左侧展示 5 个候选词在温度 0.4、1.0、2.5 下的 Softmax 概率柱状对比，右侧展示 Top-p=0.90 保留前 3 个词重归一化后在 [0, 1) 区间用 u=0.68 抽中波光" caption="图 3：温度系数 τ 对分类分布形状的调节（左），以及 Top-p = 0.90 截断重归一化与逆变换区间采样（右）" %}

对照图 3 的 $$5$$ 个候选词（“涟漪”“波光”“微澜”“水花”“石头”，原始打分 $$\mathbf{z} = [2.4, 1.8, 0.9, 0.1, -0.8]^\top$$）：在标准温度 $$\tau = 1.0$$ 下，Softmax 概率依次为 $$[0.5227, 0.2869, 0.1166, 0.0524, 0.0213]^\top$$；降温到 $$\tau = 0.4$$ 时向首位集中为 $$[0.7999, 0.1785, 0.0188, 0.0025, 0.0003]^\top$$；升温到 $$\tau = 2.5$$ 时平缓化为 $$[0.3320, 0.2612, 0.1822, 0.1323, 0.0923]^\top$$。在 $$\tau = 1.0$$ 下执行 Top-$$p = 0.90$$ 核采样时，前两个词累积和为 $$0.5227 + 0.2869 = 0.8096 < 0.90$$，加上第 $$3$$ 个词“微澜”后达到 $$0.9263 \ge 0.90$$，于是裁掉后两个词并同除以 $$0.9263$$，得到重归一化分布 $$[0.5644, 0.3097, 0.1259, 0, 0]^\top$$；均匀随机数 $$u = 0.68$$ 落在第二个累积区间 $$[0.5644, 0.8741)$$ 内，即命中“波光”。

### 权重矩阵的高斯初始化尺度

从零开始预训练大模型时，每一层线性投影矩阵 $$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$ 在第 $$0$$ 步还没有见过任何语料，需要先填入初始数值。首先不能把矩阵全填成 $$0$$（或同一个常数）：那样同一层的所有输出通道在前向计算与第五篇推导的[线性层反向传播](/notes/math-05-chain-rule-matrix-calculus/#eq-grad-w)中会拿到完全相同的数值和梯度，所有神经元永远同步增减，无法分化出不同特征。

为打破对称性，标准做法是从零均值高斯分布 $$W_{ij} \sim \mathcal{N}(0, \sigma^2)$$ 独立抽样填充。关键在于尺度参数 $$\sigma$$ 该取多大？取输入向量 $$\mathbf{h} = [1, 1, \dots, 1]^\top \in \mathbb{R}^{d_{\text{in}}}$$（每个输入分量幅度为 $$1$$），经过一层无偏置线性变换 $$\mathbf{y} = W^\top \mathbf{h}$$ 后，任意一个输出分量 $$y_j = \sum_{i=1}^{d_{\text{in}}} W_{ij}$$ 是 $$d_{\text{in}}$$ 个相互独立且服从 $$\mathcal{N}(0, \sigma^2)$$ 的高斯变量之和。利用独立高斯变量的可加性（两个独立零均值高斯 $$\mathcal{N}(0, \sigma_1^2)$$ 与 $$\mathcal{N}(0, \sigma_2^2)$$ 之和服从 $$\mathcal{N}(0, \sigma_1^2 + \sigma_2^2)$$，下一篇用方差性质证明），叠加 $$d_{\text{in}}$$ 项后输出分量服从

$$
y_j = \sum_{i=1}^{d_{\text{in}}} W_{ij} \sim \mathcal{N}\bigl(0,\, d_{\text{in}}\sigma^2\bigr)
$$
{: #eq-init-scale }

对比[式](#eq-gaussian-1d)可知，输出分量的典型波动尺度（标准差）变成了 $$\sqrt{d_{\text{in}}}\,\sigma$$。设隐藏层维度 $$d_{\text{in}} = 1024$$（故 $$\sqrt{d_{\text{in}}} = 32$$），对比三种 $$\sigma$$ 取值连过 $$6$$ 层线性矩阵后的后果：

1. 若直接取标准正态 $$\sigma = 1.0$$，每过一层幅度放大 $$32$$ 倍，连过 $$6$$ 层放大 $$32^6 \approx 1.07 \times 10^9$$ 倍，后续激活与 Softmax 立刻饱和或溢出；
2. 若取得过小如 $$\sigma = 0.001$$，每过一层幅度缩成 $$32 \times 0.001 = 0.032$$ 倍，连过 $$6$$ 层衰减到 $$0.032^6 \approx 1.07 \times 10^{-9}$$，信号与梯度全部归零；
3. 令 $$\sqrt{d_{\text{in}}}\,\sigma = 1$$，即取 $$\sigma = 1 / \sqrt{d_{\text{in}}}$$（$$d_{\text{in}} = 1024$$ 时为 $$1 / 32 = 0.03125$$），无论穿过多少层，各层激活的典型尺度始终稳定在 $$1$$ 附近（Glorot 初始化兼顾反向梯度把分母取为 $$\sqrt{(d_{\text{in}} + d_{\text{out}}) / 2}$$，He 初始化针对 ReLU 截掉负半轴一半能量取 $$\sigma = \sqrt{2 / d_{\text{in}}}$$；常见 Transformer 预训练配置里填写的 `initializer_range = 0.02` 也正是对应 $$d \approx 2500$$ 量级的 $$1 / \sqrt{d}$$）。

下表汇总了本篇介绍的五种基础分布及其在大模型中的角色：

| 分布名称与记号 | 类型与取值范围 | 质量函数 PMF 或密度函数 PDF | 参数含义与约束 | 大模型中的典型场景 |
| --- | --- | --- | --- | --- |
| 伯努利 $$\mathrm{Bernoulli}(p)$$ | 离散，$$x \in \{0, 1\}$$ | $$p^x (1 - p)^{1 - x}$$ | 成功概率 $$p \in [0, 1]$$ | 二分类判定、奖励或安全标签建模 |
| 二项 $$\mathrm{Binomial}(n, p)$$ | 离散，$$k \in \{0, \dots, n\}$$ | $$\binom{n}{k} p^k (1 - p)^{n - k}$$ | 试验次数 $$n$$，单次概率 $$p$$ | 多次采样评测（如 `pass@k` 通过率计算） |
| 分类 $$\mathrm{Categorical}(\mathbf{p})$$ | 离散，$$k \in \{1, \dots, K\}$$ | $$P(X = k) = p_k$$（独热写法 $$\prod_k p_k^{y_k}$$） | $$p_k \ge 0$$ 且 $$\sum_{k=1}^K p_k = 1$$ | Softmax 词表输出分布、温度与核采样 |
| 均匀 $$\mathcal{U}(a, b)$$ | 连续，$$x \in [a, b]$$ | $$1 / (b - a)$$ | 区间端点 $$a < b$$ | 伪随机源 $$\mathcal{U}(0, 1)$$ 驱动词表逆变换抽样 |
| 高斯 $$\mathcal{N}(\mu, \sigma^2)$$ | 连续，$$x \in (-\infty, +\infty)$$ | $$\frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$ | 中心 $$\mu \in \mathbb{R}$$，尺度 $$\sigma > 0$$ | 权重矩阵 $$1/\sqrt{d}$$ 初始化、随机隐层重参数化 |

## 参考资料

- Joseph K. Blitzstein、Jessica Hwang，[Introduction to Probability](https://projects.iq.harvard.edu/stat110/home)（第 2 版），CRC Press，2019，第 3 章 Random Variables and Their Distributions、第 5 章 Continuous Random Variables（PMF、PDF、CDF 以及伯努利、二项、均匀与正态分布的系统推导）。
- Marc Peter Deisenroth、A. Aldo Faisal、Cheng Soon Ong，[Mathematics for Machine Learning](https://mml-book.github.io/)，Cambridge University Press，2020，第 6.2 节 Discrete and Continuous Probabilities、第 6.5 节 Gaussian Distribution。
- Ari Holtzman、Jan Buys、Li Du、Maxwell Forbes、Yejin Choi，[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)，ICLR 2020（分析全词表长尾采样退化现象并提出 Top-$$p$$ 核采样）。
- Xavier Glorot、Yoshua Bengio，[Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html)，AISTATS 2010；Kaiming He、Xiangyu Zhang、Shaoqing Ren、Jian Sun，[Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852)，ICCV 2015（深层神经网络前向激活与反向梯度的初始化尺度推导）。
