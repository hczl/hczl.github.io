---
title: "大模型的数学基础（十）：熵、交叉熵与 KL 散度"
description: "从四种告警状态的二进制编码位数算起，依次定义自信息、香农熵、交叉熵与 KL 散度，用切线不等式证明吉布斯不等式并对比前向与反向 KL 的非对称拟合行为，最后落到大模型知识蒸馏的软标签交叉熵梯度与强化学习后训练的参考策略 KL 惩罚。"
date: 2026-12-14 11:50:00 +0800
tags: [数学, 信息论, 概率统计]
math: true
series: math
series_order: 10
---

上一篇从最大似然估计出发，在单样本真实标签为独热向量 $$\mathbf{y} = [y_1, \dots, y_K]^\top$$ 时，推出了分类负对数似然损失 $$-\sum_{k=1}^K y_k \log q_k = -\log q_{y^*}$$（为便于同时讨论两个不同的概率分布，本篇统一用 $$\mathbf{p}$$ 表示目标真实分布，用 $$\mathbf{q}$$ 表示模型预测分布）。深度学习框架普遍把这同一个算式命名为“交叉熵损失（Cross-Entropy Loss）”，而且当目标分布 $$\mathbf{p}$$ 不再是非 $$0$$ 即 $$1$$ 的硬独热标签时（例如把大教师模型输出的软概率分布 $$\mathbf{p} = [0.62, 0.28, 0.09, 0.01]^\top$$ 蒸馏给小学生模型 $$\mathbf{q}$$，或者在强化学习后训练里限制策略模型 $$\pi_\theta$$ 不要偏离初始参考模型 $$\pi_{\mathrm{ref}}$$ 太远），都需要一把通用的标量标尺来度量“单个概率分布自身的不确定程度”以及“两个概率分布之间的差异代价”。

信息论给出的三把递进标尺分别是香农熵（Shannon Entropy）、交叉熵（Cross-Entropy）与 KL 散度（Kullback-Leibler Divergence）。

## 自信息与香农熵：一个分布有多难猜

先看一个用二进制 `0`、`1` 传输状态编号的具体例子。设一台服务器的监控系统会报出 $$4$$ 种互斥状态 $$A, B, C, D$$，每次需要发送一串二进制位告诉接收端当前发生了哪种状态：

1. 等概率情形：设 $$4$$ 种状态出现的概率完全相等，构成分布列向量 $$\mathbf{p}^{(1)} = [1/4, 1/4, 1/4, 1/4]^\top$$。因为没有任何偏向，最省位数的办法是给 $$A, B, C, D$$ 分别分配等长的 $$2$$ 位二进制码 `00`、`01`、`10`、`11`（相当于连续问两个对半拆分的“是或否”问题：先问“属于前两种状态吗”，再问“是其中第一种吗”）。此时每条告警固定消耗 $$2$$ 比特（bit），长期平均编码长度也是 $$2$$ 比特。注意每个状态的编码位数 $$2$$ 恰好等于 $$-\log_2(1 / 4) = \log_2 4 = 2$$。
2. 偏斜概率情形：设日常运行中正常心跳 $$A$$ 占一半（$$1/2$$），轻度告警 $$B$$ 占 $$1/4$$，一般错误 $$C$$ 与严重故障 $$D$$ 各占 $$1/8$$，分布列向量为 $$\mathbf{p}^{(2)} = [1/2, 1/4, 1/8, 1/8]^\top$$。因为 $$A$$ 最常出现，给常见状态分短码、给罕见状态分长码就能压低总体平均位数：令 $$A$$ 编为 `0`（$$1$$ 位），$$B$$ 编为 `10`（$$2$$ 位），$$C$$ 编为 `110`（$$3$$ 位），$$D$$ 编为 `111`（$$3$$ 位）。由于任何一个码都不充当另一个码的开头前缀，接收端顺着比特流读下去不会产生任何歧义。按第八篇的[数学期望公式](/notes/math-08-expectation-variance-estimation/#eq-exp-def)，把每种状态的位数乘上各自发生的概率求和，长期平均每条告警消耗的位数降为

$$
\frac{1}{2} \times 1 + \frac{1}{4} \times 2 + \frac{1}{8} \times 3 + \frac{1}{8} \times 3 = 0.5 + 0.5 + 0.375 + 0.375 = 1.75\text{ 比特}
$$

核对 $$\mathbf{p}^{(2)}$$ 里每个状态分配的最优位数：$$-\log_2(1/2) = 1$$ 位，$$-\log_2(1/4) = 2$$ 位，$$-\log_2(1/8) = 3$$ 位，每一项都严格等于 $$-\log_2 p_k$$。

为什么一个概率为 $$p \in (0, 1]$$ 的单个事件发生时，它携带的信息量（或消除的不确定度）要写成 $$-\log p$$？对照日常直觉检验三条基本要求：第一，板上钉钉的必然事件（$$p = 1$$）发生时没有任何意外，信息量应当为 $$0$$；第二，越罕见的事件（$$p$$ 越小）一旦发生，带来的意外程度越高，信息量应当随 $$p$$ 减小而严格单调递增；第三，若两个相互独立的事件（概率分别为 $$p_1$$ 和 $$p_2$$，按第六篇[独立乘积规则](/notes/math-06-probability-basics/#eq-indep)同时发生的联合概率为 $$p_1 p_2$$）一并发生，获知两件事的总信息量应当等于分别获知每件事的信息量之和。在满足严格单调性的函数里，只有对数函数族 $$-c\ln p$$（$$c > 0$$）能把括号内的乘法 $$p_1 p_2$$ 变成外面的加法且满足 $$p = 1$$ 时为 $$0$$；选定对数底数（确定比例常数 $$c$$）后，就得到单个事件 $$x$$ 的自信息（Self-Information，也称惊奇度 Surprisal），它是一个非负标量：

$$
I(x) = -\log p(x) = \log \frac{1}{p(x)}
$$
{: #eq-self-info }

对数底数的选取只相当于换算度量单位：以 $$2$$ 为底（$$\log_2$$）时单位称为比特（bit），直接对应二进制位数；在微积分推导和神经网络训练中，为了求导时不反复多出常数因子 $$1 / \ln 2$$，统一取自然对数 $$\ln$$（本系列沿用机器学习惯例记作 $$\log$$），对应的信息单位称为奈特（nat），两者仅相差固定换算比例 $$1\text{ 比特} = \ln 2 \approx 0.6931\text{ 奈特}$$。

单个事件的自信息 $$-\log p_k$$ 只反映某一次具体结果有多意外；要想用一个单独的实数概括整个离散概率分布列向量 $$\mathbf{p} = [p_1, \dots, p_K]^\top$$ 在抽样揭晓之前“平均有多难猜”，只需对自信息求分布 $$\mathbf{p}$$ 下的数学期望，称为香农熵（Shannon Entropy，简称熵），记作标量 $$H(\mathbf{p})$$：

$$
H(\mathbf{p}) = \mathbb{E}_{x \sim \mathbf{p}}\bigl[-\log p(x)\bigr] = -\sum_{k=1}^{K} p_k \log p_k
$$
{: #eq-entropy-def }

当某个类别的概率 $$p_k = 0$$ 时，虽然 $$\log 0$$ 无定义，但当 $$p \to 0^+$$ 时 $$p$$ 趋近于零的速度远快于 $$\log p$$ 趋向 $$-\infty$$ 的速度（例如 $$p = 10^{-6}$$ 时 $$-p\ln p \approx 0.0000138$$，微积分极限满足 $$\lim_{p \to 0^+} p \log p = 0$$），从未发生的不可能事件对平均不确定度没有贡献，因此信息论统一约定 $$0 \log 0 = 0$$。

用三个典型分布核对标量 $$H(\mathbf{p})$$ 的取值规律：

1. 完全确定分布（最小熵为 $$0$$）：若某一个类别概率 $$p_1 = 1$$、其余类别概率全为 $$0$$（如独热标签向量 $$\mathbf{y}$$），结果毫无悬念，$$H(\mathbf{y}) = -1\log 1 = 0$$。由于所有 $$p_k \in [0, 1]$$ 均满足 $$-p_k \log p_k \ge 0$$，任意离散分布的香农熵恒非负（$$H(\mathbf{p}) \ge 0$$）。
2. 二值伯努利分布 $$\mathbf{p} = [p, 1 - p]^\top$$：熵为 $$H_b(p) = -p\log p - (1 - p)\log(1 - p)$$。如本节下方图 1 左侧所示，它在 $$p = 0$$ 和 $$p = 1$$ 两端为 $$0$$；在正反概率偏斜如 $$p = 0.1$$ 时约为 $$0.469$$ 比特（$$0.325$$ 奈特）；当且仅当 $$p = 0.5$$ 正反各半、最难猜测时达到最高峰 $$1.0$$ 比特（$$\ln 2 \approx 0.693$$ 奈特）。
3. $$K$$ 类均匀分布（最大熵为 $$\log K$$）：当 $$K$$ 个类别等可能出现（每个 $$p_k = 1 / K$$）时，$$H(\mathbf{p}) = -\sum_{k=1}^K \frac{1}{K}\log\frac{1}{K} = \log K$$（第三节将证明 $$\log K$$ 是所有 $$K$$ 类分布可达到的熵最大值）。两边取自然指数得 $$\exp\bigl(H(\mathbf{p})\bigr) = K$$，把奈特单位的熵还原成了该分布自身的“等效等可能候选项个数”（上一篇评测模型的[困惑度](/notes/math-09-maximum-likelihood-estimation/#eq-perplexity)在期望意义下对应下节的 $$\exp\bigl(H(\mathbf{p}, \mathbf{q}_\theta)\bigr)$$，当模型分布 $$\mathbf{q}_\theta$$ 与真实分布 $$\mathbf{p}$$ 完全一致时便达到该固有下界 $$\exp\bigl(H(\mathbf{p})\bigr)$$）。

{% include figure.html src="/assets/images/math-10-entropy-cross-entropy-kl/01-entropy-coding.svg" alt="左侧展示二值伯努利分布香农熵拱形曲线在 p=0 与 1 处为 0、在 p=0.5 达到峰值 1.0 比特，右侧对比四状态均匀分布（平均码长 2.00 比特）与偏斜分布（高频状态分 1 位短码后平均码长降至 1.75 比特）" caption="图 1：二值伯努利分布的香农熵曲线（左），以及四状态均匀分布与偏斜分布的最优二进制编码平均位数对比（右）" %}

## 交叉熵与 KL 散度：用错分布多付出的代价

第一节的偏斜算例里，真实告警概率分布 $$\mathbf{p} = [1/2, 1/4, 1/8, 1/8]^\top$$ 的各项概率恰好都是 $$2$$ 的负整数次幂，因此理想码长 $$-\log_2 p_k = [1, 2, 3, 3]$$ 全是正整数，前缀码精确达到了香农无损编码定理给出的理论平均码长下界 $$H_2(\mathbf{p}) = 1.75$$ 比特（对一般分布，$$-\log_2 q_k$$ 可以不是整数，最优二进制前缀码的平均码长 $$L^*$$ 满足 $$H_2(\mathbf{p}) \le L^* < H_2(\mathbf{p}) + 1$$）。现在设想真实分布 $$\mathbf{p}$$ 未知，我们改按某个估计的模型分布 $$\mathbf{q} = [q_1, q_2, q_3, q_4]^\top$$ 设计理想码长 $$-\log_2 q_k$$，在真实发生频率仍为 $$\mathbf{p}$$ 的情况下，理论平均码长会变成多少比特？

拿两套各分量为 $$2^{-m}$$（同样能精确实现为整数码长）的估计分布 $$\mathbf{q}$$ 代入核对，求平均时外层权重固定乘真实概率 $$p_k$$，码长按模型估计的 $$-\log_2 q_k$$ 计算：

1. 若模型估计为均匀分布 $$\mathbf{q} = [1/4, 1/4, 1/4, 1/4]^\top$$（给四种状态全部配 $$-\log_2(1/4) = 2$$ 位码）：理论平均码长为 $$\frac{1}{2}\times 2 + \frac{1}{4}\times 2 + \frac{1}{8}\times 2 + \frac{1}{8}\times 2 = 2.00$$ 比特，比理论下界 $$1.75$$ 比特多出了 $$2.00 - 1.75 = 0.25$$ 比特。
2. 若模型把冷热门完全猜反，估计成 $$\mathbf{q}' = [1/8, 1/8, 1/4, 1/2]^\top$$（反倒给最常见的 $$A$$ 配了 $$3$$ 位长码，给罕见的 $$D$$ 配了 $$1$$ 位短码）：理论平均码长变成 $$\frac{1}{2}\times 3 + \frac{1}{4}\times 3 + \frac{1}{8}\times 2 + \frac{1}{8}\times 1 = 2.625$$ 比特，比理论下界多出了 $$2.625 - 1.75 = 0.875$$ 比特。

上面算出的“按模型分布 $$\mathbf{q}$$ 分配理想码长、在真实分布 $$\mathbf{p}$$ 下的理论平均码长”（如 $$2.00$$ 比特与 $$2.625$$ 比特），以及扣掉真实分布固有熵 $$H(\mathbf{p})$$ 之后“因 $$\mathbf{q}$$ 偏离 $$\mathbf{p}$$ 而多付出的额外平均代价”（如 $$0.25$$ 比特与 $$0.875$$ 比特），分别对应信息论中的交叉熵与 KL 散度。切回微积分通用的自然对数 $$\log$$ 写出定义前，先统一约定零概率边界项的取值：当 $$p_k = 0$$ 时，无论 $$q_k > 0$$ 还是 $$q_k = 0$$，该项对交叉熵和 KL 散度的贡献均记为 $$0$$（即 $$0\log q_k = 0$$、$$0\log(0 / q_k) = 0$$）；当 $$p_k > 0$$ 而 $$q_k = 0$$ 时，该项取 $$+\infty$$。因此在有限类别下，只要所有 $$p_k > 0$$ 的位置都满足 $$q_k > 0$$，下面两个量就都是有限实数：

1. 交叉熵（Cross-Entropy）：给定同一取值集合上的真实分布向量 $$\mathbf{p} = [p_1, \dots, p_K]^\top$$ 与模型分布向量 $$\mathbf{q} = [q_1, \dots, q_K]^\top$$，将模型自信息 $$-\log q_k$$ 按真实概率 $$p_k$$ 加权求和，得到标量 $$H(\mathbf{p}, \mathbf{q})$$：

   $$
   H(\mathbf{p}, \mathbf{q}) = \mathbb{E}_{x \sim \mathbf{p}}\bigl[-\log q(x)\bigr] = -\sum_{k=1}^{K} p_k \log q_k
   $$
   {: #eq-cross-entropy }

2. KL 散度（Kullback-Leibler Divergence，又称相对熵 Relative Entropy）：从交叉熵 $$H(\mathbf{p}, \mathbf{q})$$ 中减去真实分布自身的香农熵 $$H(\mathbf{p})$$，单独提取出模型分布 $$\mathbf{q}$$ 偏离真实分布 $$\mathbf{p}$$ 造成的额外罚分，记作标量 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$$（中间用双竖线 $$\parallel$$ 分隔，提醒第一个位置与第二个位置的角色不能对调；对 $$p_k > 0,\; q_k > 0$$ 的项利用 $$\log p_k - \log q_k = \log(p_k / q_k)$$ 合并对数项）：

   $$
   \begin{aligned}
   D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) &= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p}) \\
   &= -\sum_{k=1}^{K} p_k \log q_k - \!\left(-\sum_{k=1}^{K} p_k \log p_k\right) \\
   &= \sum_{k=1}^{K} p_k \log \frac{p_k}{q_k}
   \end{aligned}
   $$
   {: #eq-kl-def }

   对于具有概率密度 $$p(x)$$ 与 $$q(x)$$ 的连续型随机变量，将[式](#eq-kl-def)中的求和替换为定积分：$$D_{\mathrm{KL}}(p \parallel q) = \int_{-\infty}^{+\infty} p(x)\log\frac{p(x)}{q(x)}\,\mathrm{d}x$$（若 $$q(x) = 0$$ 的区域在 $$p$$ 下具有正概率，则散度取 $$+\infty$$；顺带注意连续分布的微分熵 $$-\int p(x)\log p(x)\,\mathrm{d}x$$ 可以为负数，例如 $$\mathcal{U}(0, 1/2)$$ 的密度为 $$2$$、微分熵为 $$-\log 2 < 0$$，但连续 KL 散度依然恒非负）。

把[式](#eq-kl-def)移项写成“总代价等于固有不确定度加分布偏差”的分解式，就能把最大似然估计、交叉熵损失与 KL 散度三件事打通：

$$
H(\mathbf{p}, \mathbf{q}_\theta) = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}_\theta)
$$
{: #eq-ce-decomp }

当目标分布 $$\mathbf{p}$$ 固定、在训练集上调整神经网络参数 $$\theta$$ 来最小化交叉熵 $$H(\mathbf{p}, \mathbf{q}_\theta)$$ 时，观察[式](#eq-ce-decomp)右边的两项：

- 第一项 $$H(\mathbf{p}) = -\sum_{k=1}^K p_k \log p_k$$ 完全由给定的目标分布 $$\mathbf{p}$$ 决定，不含任何模型参数 $$\theta$$。因此在交叉熵有限且关于 $$\theta$$ 可微的参数区域内，$$H(\mathbf{p}, \mathbf{q}_\theta)$$ 与 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}_\theta)$$ 只相差常数 $$H(\mathbf{p})$$，对 $$\theta$$ 拥有完全相同的梯度和相同的极小值点集合，优化方向都是把模型预测分布 $$\mathbf{q}_\theta$$ 拉向目标分布 $$\mathbf{p}$$。
- 特化到常规分类任务：单条样本的真实标签是独热向量 $$\mathbf{p} = \mathbf{y}$$（第 $$y^*$$ 项为 $$1$$、其余为 $$0$$）。一方面独热分布完全确定，固有熵 $$H(\mathbf{y}) = 0$$，此时交叉熵直接等于 KL 散度；另一方面将 $$\mathbf{p} = \mathbf{y}$$ 代入[式](#eq-cross-entropy)即得 $$H(\mathbf{y}, \mathbf{q}_\theta) = -\sum_{k=1}^K y_k \log q_k = -\log q_{y^*}$$，与上一篇由分类分布最大似然推出的[负对数似然损失](/notes/math-09-maximum-likelihood-estimation/#eq-categorical-nll)逐字重合。这就是深度学习里“最大化似然”“最小化负对数似然”“最小化交叉熵”与“最小化数据分布到模型分布的 KL 散度”四句话指向同一个训练目标的数学原因。

## 吉布斯不等式与 KL 散度的非对称性

用 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$$ 衡量两个分布的差异时，有两条核心性质直接决定了生成模型与强化学习损失的设计方式：一条是它永远不会取负值，另一条是交换 $$\mathbf{p}$$ 与 $$\mathbf{q}$$ 的先后顺序会产生截然不同的拟合倾向。

### 非负性证明（吉布斯不等式）

刚才四状态算例里无论用均匀分布还是反猜分布，算出的交叉熵都大于真实熵 $$1.75$$ 比特。有没有可能凑出一个巧妙的分布 $$\mathbf{q} \ne \mathbf{p}$$，反而让交叉熵 $$H(\mathbf{p}, \mathbf{q})$$ 比真实熵 $$H(\mathbf{p})$$ 更小（即 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) < 0$$）？

借助自然对数函数 $$f(u) = \log u$$（$$u > 0$$）的一条切线不等式，四步即可严格证明不可能：

1. 求曲线 $$f(u) = \log u$$ 在 $$u = 1$$ 处的切线：在 $$u = 1$$ 处函数值为 $$\log 1 = 0$$，一阶导数 $$f'(u) = 1 / u$$ 在 $$u = 1$$ 处斜率为 $$1$$，因此切线方程为 $$y = u - 1$$。再看二阶导数 $$f''(u) = -1 / u^2 < 0$$ 在 $$(0, +\infty)$$ 上处处严格为负，说明整条对数曲线一直向下弯曲，除了在切点 $$u = 1$$ 处与切线重合取等号外，其余所有 $$u > 0$$ 的位置都严格压在切线 $$u - 1$$ 的下方（见本节末图 2 左侧）：

   $$
   \log u \le u - 1 \qquad (u > 0)
   $$
   {: #eq-log-bound }

2. 对所有满足 $$p_k > 0$$ 的下标 $$k$$，先检查 $$q_k = 0$$ 的极端情况：一旦某项 $$p_k > 0$$ 而模型给出 $$q_k = 0$$，$$p_k \log(p_k / q_k) = +\infty$$，KL 散度发散为正无穷，自然大于 $$0$$。下设所有 $$p_k > 0$$ 的位置均有 $$q_k > 0$$，令 $$u = q_k / p_k > 0$$ 代入[式](#eq-log-bound)，两边同乘 $$-1$$ 翻转不等号（利用 $$-\log(q_k / p_k) = \log(p_k / q_k)$$）：

   $$
   \log \frac{p_k}{q_k} \ge 1 - \frac{q_k}{p_k}
   $$

   等号成立的条件是 $$q_k / p_k = 1$$，即 $$q_k = p_k$$。

3. 不等式两边同乘正数 $$p_k$$，并对所有 $$p_k > 0$$ 的下标求和：

   $$
   \begin{aligned}
   D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) = \sum_{k:\,p_k > 0} p_k \log \frac{p_k}{q_k} &\ge \sum_{k:\,p_k > 0} p_k \!\left(1 - \frac{q_k}{p_k}\right) \\
   &= \sum_{k:\,p_k > 0} p_k - \sum_{k:\,p_k > 0} q_k
   \end{aligned}
   $$

4. 化简右端两项和：$$\mathbf{p}$$ 的所有正概率之和 $$\sum_{k:\,p_k > 0} p_k = 1$$；而 $$\mathbf{q}$$ 作为合法概率分布满足全集总和 $$\sum_{k=1}^K q_k = 1$$ 且每项 $$q_k \ge 0$$，只挑出其中一部分下标求和必然不超过 $$1$$（即 $$\sum_{k:\,p_k > 0} q_k \le 1$$）。两项相减大于等于 $$1 - 1 = 0$$，即得信息论中的吉布斯不等式（Gibbs' Inequality）：

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0, \qquad H(\mathbf{p}, \mathbf{q}) \ge H(\mathbf{p})
$$
{: #eq-gibbs }

要令[式](#eq-gibbs)中的不等号取等（即 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) = 0$$，此时交叉熵取到最小值 $$H(\mathbf{p}, \mathbf{q}) = H(\mathbf{p})$$），推导中的每一步不等号都必须同时取等：在 $$p_k > 0$$ 的所有位置必须有 $$q_k = p_k$$，这已经用完了总概率 $$1$$，迫使 $$p_k = 0$$ 的位置也只能有 $$q_k = 0$$，即两个分布完全相等（$$\mathbf{q} = \mathbf{p}$$）。再把均匀分布 $$\mathbf{u} = [1/K, \dots, 1/K]^\top$$ 代入[式](#eq-gibbs)的 $$\mathbf{q}$$ 位置：由于 $$H(\mathbf{p}, \mathbf{u}) = -\sum_{k=1}^K p_k \log(1/K) = \log K$$，立刻证得 $$H(\mathbf{p}) \le \log K$$，且当且仅当 $$\mathbf{p} = \mathbf{u}$$ 时取等号，补齐了第一节“$$K$$ 类分布中均匀分布熵最大”的严格证明。

### 前向 KL 与反向 KL 的非对称性

在第二篇的几何空间里，两点之间的欧氏距离满足对称性 $$\lVert \mathbf{p} - \mathbf{q} \rVert_2 = \lVert \mathbf{q} - \mathbf{p} \rVert_2$$；但 KL 散度不满足对称性，交换两个分布的位置后，一般有 $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ne D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p})$$（这也是它只能称为“散度”而不能称为几何“距离”的原因）。先拿最简单的二分类分布 $$\mathbf{p} = [0.9, 0.1]^\top$$ 与 $$\mathbf{q} = [0.5, 0.5]^\top$$ 手算核对：

$$
\begin{aligned}
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) &= 0.9 \log \frac{0.9}{0.5} + 0.1 \log \frac{0.1}{0.5} \approx 0.5290 - 0.1609 = 0.3681\text{ 奈特} \\
D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p}) &= 0.5 \log \frac{0.5}{0.9} + 0.5 \log \frac{0.5}{0.1} \approx -0.2939 + 0.8047 = 0.5108\text{ 奈特}
\end{aligned}
$$

两个方向的数值不等，背后的惩罚权重分配也正好相反。具体考察用一元单峰高斯模型 $$q_\theta(x) = \mathcal{N}(\mu, v)$$ 去拟合具有两个分离高峰的真实混合高斯分布 $$p(x)$$（例如一道开放问答题存在两种风格迥异但都正确的回答模式，中间夹着低概率的不通顺混合区，见下图 2 右侧蓝色双峰曲线），对比最小化两个方向的 KL 散度会把单高斯 $$q_\theta$$ 推向哪里：

1. 前向 KL（Forward KL），即最小化 $$D_{\mathrm{KL}}(p \parallel q_\theta) = \int p(x)\log\frac{p(x)}{q_\theta(x)}\,\mathrm{d}x$$：加权系数是真实密度 $$p(x)$$。只要某个区域真实分布有正概率，一旦模型在那里的密度 $$q_\theta(x) \to 0^+$$，$$\log\bigl(p(x) / q_\theta(x)\bigr)$$ 就会急剧膨胀；把单高斯密度代入展开可知，最小化 $$-\int p(x)\log q_\theta(x)\,\mathrm{d}x = \frac{1}{2}\log(2\pi v) + \frac{\mathrm{Var}_p(X) + (\mathbb{E}_p[X] - \mu)^2}{2v}$$ 的唯一最优解恰为匹配目标分布的总均值与总方差（$$\mu^* = \mathbb{E}_p[X]$$、$$v^* = \mathrm{Var}_p(X)$$）。因此单高斯模型不得不把中心架在两个真峰正中间的低谷区，并拉宽方差同时覆盖双峰（图 2 右侧红色虚线，常称为“覆盖多峰”倾向）。标准最大似然预训练与监督微调最小化的正是前向 KL。
2. 反向 KL（Reverse KL），即调换位置最小化 $$D_{\mathrm{KL}}(q_\theta \parallel p) = \int q_\theta(x)\log\frac{q_\theta(x)}{p(x)}\,\mathrm{d}x$$：加权系数换成了模型自己的密度 $$q_\theta(x)$$。在 $$p(x) = 0$$ 的禁区，只要 $$q_\theta(x) > 0$$ 散度就发散为 $$+\infty$$；在中间低谷区 $$p(x)$$ 极小时，若模型像红线那样把大量概率质量铺在低谷里，$$\log\bigl(q_\theta(x) / p(x)\bigr)$$ 也会产生高额罚分。反过来，若单峰模型退守到其中一个真峰附近、在另一座远峰上令 $$q_\theta(x) \approx 0$$，远峰处的被积项趋于 $$0$$（注意放弃一座峰仍需承担把全部概率质量集中到单侧的有限代价，例如离散双峰 $$p = [0.5, 0.5]^\top$$ 下取单峰 $$q = [1, 0]^\top$$ 的反向 KL 为 $$\log 2 \approx 0.6931$$ 奈特，并非为零，但远小于横跨深度低谷的罚分）。结果单高斯 $$q_\theta$$ 的局部极小解会紧缩在其中一个高概率真峰上（图 2 右侧绿色实线示意，常称为“寻峰”倾向）。

{% include figure.html src="/assets/images/math-10-entropy-cross-entropy-kl/02-gibbs-forward-reverse-kl.svg" alt="左侧展示对数曲线 y=log u 处处位于切线 y=u−1 下方且仅在 u=1 处相切，右侧展示单高斯模型拟合对称双峰高斯混合目标时前向 KL 拉宽覆盖双峰而反向 KL 紧缩在右侧单峰附近" caption="图 2：切线不等式 log u ≤ u − 1 证明 KL 非负（左），以及单峰高斯模型在前向 KL（匹配均值方差拉宽覆盖）与反向 KL（单峰紧缩示意）下的非对称拟合对比（右）" %}

## 在大模型里

### 标签平滑与知识蒸馏中的软分布交叉熵梯度

在常规词元分类训练中，单步目标分布是硬独热向量 $$\mathbf{y}$$（正确词元为 $$1$$，其余 $$V - 1$$ 个词元全为 $$0$$），损失为 $$-\log q_{y^*}$$。若单独看某一个位置且允许打分自由变动，要令 $$q_{y^*} = e^{z_{y^*}} / \sum_{j=1}^V e^{z_j}$$ 趋近 $$1$$（使损失趋于 $$0$$），正确词元与每个错误词元的打分差 $$z_{y^*} - z_k$$ 都需推向 $$+\infty$$；在带噪语料或有限样本上，这种无界推高打分差的压力容易令模型输出过度自信。

标签平滑（Label Smoothing）通过给目标分布掺入一小部分均匀分布（混合比例 $$\epsilon \in (0, 1)$$，如 $$\epsilon = 0.1$$），把硬独热向量 $$\mathbf{y}$$ 软化成处处大于零的目标分布 $$\tilde{\mathbf{p}}$$：

$$
\tilde{p}_k = (1 - \epsilon) y_k + \frac{\epsilon}{V}
$$
{: #eq-label-smoothing }

此时正确词目标概率为 $$1 - \epsilon + \epsilon / V$$，每个错误词目标概率为 $$\epsilon / V$$。根据吉布斯不等式[式](#eq-gibbs)，最小化交叉熵 $$H(\tilde{\mathbf{p}}, \mathbf{q}_\theta)$$ 在 $$\mathbf{q}_\theta = \tilde{\mathbf{p}}$$ 时即达到全局理论下界 $$H(\tilde{\mathbf{p}})$$，正确词与错误词的最优打分差只需停在有限常数 $$\log\frac{(1 - \epsilon)V + \epsilon}{\epsilon}$$ 处（例如 $$V = 4,\; \epsilon = 0.1$$ 时平滑目标为 $$[0.925, 0.025, 0.025, 0.025]^\top$$，最优打分差为 $$\log 37 \approx 3.6109$$，最低交叉熵约为 $$0.3488$$ 奈特）。

知识蒸馏（Knowledge Distillation）则把这套软分布交叉熵用到了模型压缩上。假设想用参数量较大的教师模型（如 72B 模型）指导参数量较小的学生模型（如 7B 模型）：如果只给学生喂硬独热标签 $$\mathbf{y} = [1, 0, 0, 0]^\top$$（对应图 3 左侧的“涟漪、波光、微澜、砖块”四个候选词），学生只能学到“正确答案是涟漪”，至于“波光”和“砖块”都被一视同仁地标成 $$0$$；而教师模型在当前上下文算出的 Softmax 软分布 $$\mathbf{p}_T = [0.62, 0.28, 0.09, 0.01]^\top$$ 则额外告诉了学生近义词之间的相对合理程度（“波光”和“微澜”也是通顺搭配，“砖块”则完全不通）。

先看标准温度 $$\tau = 1$$ 下，固定教师软分布 $$\mathbf{p}_T$$、训练学生模型最小化 $$\mathbf{p}_T$$ 与学生预测分布 $$\mathbf{q}_S = \mathrm{Softmax}(\mathbf{z})$$ 之间的交叉熵 $$H(\mathbf{p}_T, \mathbf{q}_S) = -\sum_{j=1}^V p_{T,j} \log q_{S,j}$$ 时，关于学生输出层打分 $$z_k$$ 的梯度形式。把 $$q_{S,j} = e^{z_j} / \sum_{m=1}^V e^{z_m}$$ 代入拆开对数，注意教师分布所有分量之和 $$\sum_{j=1}^V p_{T,j} = 1$$：

$$
\begin{aligned}
H(\mathbf{p}_T, \mathbf{q}_S) &= -\sum_{j=1}^{V} p_{T,j} z_j + \!\left(\sum_{j=1}^{V} p_{T,j}\right)\log\!\left(\sum_{m=1}^{V} e^{z_m}\right) \\
&= -\sum_{j=1}^{V} p_{T,j} z_j + \log\!\left(\sum_{m=1}^{V} e^{z_m}\right)
\end{aligned}
$$

对任意第 $$k$$ 个打分 $$z_k$$ 求偏导：第一项线性求和中只有 $$j = k$$ 项含 $$z_k$$，导数为 $$-p_{T,k}$$；第二项对数指数和的导数在上一篇已算过，等于 $$e^{z_k} / \sum_{m=1}^V e^{z_m} = q_{S,k}$$。两项合并，任意固定软目标分布下（$$\tau = 1$$）的交叉熵梯度依然保持与独热情形完全一致的相减形式：

$$
\frac{\partial H(\mathbf{p}_T, \mathbf{q}_S)}{\partial z_k} = q_{S,k} - p_{T,k}, \qquad \nabla_{\mathbf{z}} H(\mathbf{p}_T, \mathbf{q}_S) = \mathbf{q}_S - \mathbf{p}_T
$$
{: #eq-soft-ce-grad }

只要某个候选词上学生的预测概率 $$q_{S,k}$$ 与教师的软概率 $$p_{T,k}$$ 还不一致，负梯度更新就会把学生的预测概率向量 $$\mathbf{q}_S$$ 拉向教师分布 $$\mathbf{p}_T$$（当 $$p_{T,k} > 0$$ 时，达最优时学生打分满足 $$z_k = \log p_{T,k} + C$$，其中 $$C$$ 为任意平移常数；若师生同时引入第七篇的高温 $$\tau > 0$$ 软化分布，链式求导会多出因子 $$1 / \tau$$，高温下概率差本身又约按 $$1 / \tau$$ 缩小，因此 Hinton 等人在与硬标签损失混合时给软目标损失乘上 $$\tau^2$$，使梯度量级保持为 $$\tau(\mathbf{q}_S^{(\tau)} - \mathbf{p}_T^{(\tau)})$$）。

### 强化学习后训练中的参考策略反向 KL 惩罚

在大模型强化学习后训练（如 RLHF 与 GRPO）中，策略模型 $$\pi_\theta(y \mid c)$$ 根据提示词 $$c$$ 生成回复序列 $$y$$，最大化奖励模型或规则判分器给出的得分 $$R(c, y)$$。如果只一味追求高奖励而不加约束，策略模型很容易学会钻判分器的漏洞，例如拼凑出语法破碎但恰好触发奖励模型高分偏好的怪异词串。

为了在提分的同时守住自然语言流畅度，标准做法是冻结强化学习起步时的监督微调模型作为参考策略 $$\pi_{\mathrm{ref}}(y \mid c)$$，在期望奖励后面减去一项系数为 $$\beta > 0$$ 的反向 KL 散度惩罚：

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid c)}\bigl[R(c, y)\bigr] - \beta\,D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid c) \parallel \pi_{\mathrm{ref}}(\cdot \mid c)\bigr)
$$
{: #eq-rlhf-kl-obj }

这里把正在训练的 $$\pi_\theta$$ 放在第一个位置、冻结的 $$\pi_{\mathrm{ref}}$$ 放在第二个位置（即关于参考分布的反向 KL），兼具计算与分布形态上的两重作用：第一，按第八篇的[蒙特卡洛估计](/notes/math-08-expectation-variance-estimation/#蒙特卡洛估计与强化学习后训练中的均值基线减方差){: .ref }，对当前策略模型现场采出的回复 $$y \sim \pi_\theta$$ 求样本平均即可估算该项期望，参考模型只需对同一条回复前向算一次概率；第二，在不限制分布族的理想情形下，令[式](#eq-rlhf-kl-obj)取最大值的最优分布具有指数倾斜闭式解 $$\pi^*(y \mid c) \propto \pi_{\mathrm{ref}}(y \mid c)\exp\bigl(R(c, y) / \beta\bigr)$$，凡是参考模型 $$\pi_{\mathrm{ref}}$$ 赋予极低概率的乱码（$$\pi_{\mathrm{ref}} \approx 0$$）仍被压在零附近，而在 $$\pi_{\mathrm{ref}}$$ 认为通顺的候选回复里，高奖励回复按 $$\exp(R / \beta)$$ 获得指数级放大的概率权重（$$\beta > 0$$ 有限时仍保留合理多样性，不会把所有正概率坍缩成唯一一条固定字符串）。

进一步把整条回复序列 $$y = (x_1, \dots, x_T)$$（定长 $$T$$ 或包含统一结束词元）的序列级 KL 散度落到逐个词元位置上：记第 $$t$$ 步的条件上下文为 $$h_t = (c, x_{<t})$$，由第六篇的概率链式法则 $$\log\frac{\pi_\theta(y \mid c)}{\pi_{\mathrm{ref}}(y \mid c)} = \sum_{t=1}^T \log\frac{\pi_\theta(x_t \mid h_t)}{\pi_{\mathrm{ref}}(x_t \mid h_t)}$$，先固定前缀 $$h_t$$ 对当前词元 $$x_t \sim \pi_\theta(\cdot \mid h_t)$$ 求条件期望，整条序列的 KL 散度恰好分解为各位置单步条件 KL 散度的期望之和：

$$
\begin{aligned}
& D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid c) \parallel \pi_{\mathrm{ref}}(\cdot \mid c)\bigr) \\
&\quad = \sum_{t=1}^{T} \mathbb{E}_{h_t \sim \pi_\theta}\!\Bigl[D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid h_t) \parallel \pi_{\mathrm{ref}}(\cdot \mid h_t)\bigr)\Bigr]
\end{aligned}
$$

（注意对位置 $$t = 1, \dots, T$$ 求和严格等于序列级 KL 散度；工程中若再除以回复长度 $$T$$ 取平均，则会按长度重新加权目标。）下面固定前缀 $$h_t$$，先考察按当前策略在轨采样 $$x_t \sim \pi_\theta(\cdot \mid h_t)$$ 时的单步 KL 估计性质，并设两个条件分布具有相同的正概率支撑集（有限打分下的全词表 Softmax 处处严格大于 $$0$$，天然满足该条件）。记所采词元 $$x_t$$ 处的参考与策略条件概率之比为标量 $$r_t = \pi_{\mathrm{ref}}(x_t \mid h_t) / \pi_\theta(x_t \mid h_t)$$：如果直接拿原始对数比 $$-\log r_t = \log\bigl(\pi_\theta(x_t \mid h_t) / \pi_{\mathrm{ref}}(x_t \mid h_t)\bigr)$$ 当作单步估计量，虽然它在 $$x_t \sim \pi_\theta(\cdot \mid h_t)$$ 下期望无偏，但每当单次采出的词元碰巧满足 $$\pi_\theta(x_t \mid h_t) < \pi_{\mathrm{ref}}(x_t \mid h_t)$$（即 $$r_t > 1$$）时，单步估计值 $$-\log r_t < 0$$ 会跌成负数（见下图 3 右侧红色虚线），且在 $$r_t = 1$$ 处一阶导数为 $$-1 \ne 0$$。

Schulman 提出并被 GRPO 等算法采用的做法，是在 $$-\log r_t$$ 上添一项修正项 $$(r_t - 1)$$ 构造单样本估计器：

$$
\widehat{D}_{\mathrm{KL}, t} = r_t - \log r_t - 1, \qquad r_t = \frac{\pi_{\mathrm{ref}}(x_t \mid h_t)}{\pi_\theta(x_t \mid h_t)}
$$
{: #eq-grpo-kl }

用前文刚证过的切线不等式与期望性质就能逐条核清[式](#eq-grpo-kl)的数学性质：

1. 逐词元恒非负：由第三节切线不等式[式](#eq-log-bound) $$\log r_t \le r_t - 1$$ 移项即得 $$r_t - \log r_t - 1 \ge 0$$ 对任意正实数 $$r_t > 0$$ 恒成立，且当且仅当 $$r_t = 1$$（即两个分布在当前采样词元 $$x_t$$ 上的条件概率相等，$$\pi_\theta(x_t \mid h_t) = \pi_{\mathrm{ref}}(x_t \mid h_t)$$）时单次取值等于 $$0$$（图 3 右侧绿色碗状实线）。
2. 同支撑在轨采样下期望无偏：在 $$x_t \sim \pi_\theta(\cdot \mid h_t)$$ 且两分布正概率支撑集一致的条件下，对修正项 $$r_t - 1$$ 求条件期望，分子分母中的 $$\pi_\theta(x \mid h_t)$$ 约掉，$$\mathbb{E}_{x_t \sim \pi_\theta}[r_t - 1] = \sum_{x:\,\pi_\theta(x \mid h_t) > 0} \pi_\theta(x \mid h_t)\frac{\pi_{\mathrm{ref}}(x \mid h_t)}{\pi_\theta(x \mid h_t)} - 1 = \sum_x \pi_{\mathrm{ref}}(x \mid h_t) - 1 = 0$$，故 $$\mathbb{E}_{x_t \sim \pi_\theta}[\widehat{D}_{\mathrm{KL}, t}] = D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid h_t) \parallel \pi_{\mathrm{ref}}(\cdot \mid h_t)\bigr)$$（在 GRPO 的多轮离轨更新中，样本实际采自旧策略 $$\pi_{\theta_{\mathrm{old}}}$$，一旦 $$\pi_\theta$$ 更新偏离 $$\pi_{\theta_{\mathrm{old}}}$$，直接代入上式就不再对当前策略严格无偏，第 16 篇会结合重要性采样一并说明）。
3. 两分布接近时消去一阶波动：在 $$r_t = 1$$ 附近展开对数 $$-\log r_t = -(r_t - 1) + \frac{1}{2}(r_t - 1)^2 + \cdots$$，加上 $$(r_t - 1)$$ 正好抵消了斜率为 $$-1$$ 的一阶线性波动项，使 $$\widehat{D}_{\mathrm{KL}, t} \approx \frac{1}{2}(r_t - 1)^2$$ 在 $$r_t = 1$$ 处斜率降为 $$0$$，因此在策略分布紧贴参考分布时能有效减小单步抽样波动（当两分布相距较远时，该估计器的方差则不保证一定低于 $$-\log r_t$$）。

{% include figure.html src="/assets/images/math-10-entropy-cross-entropy-kl/03-distillation-grpo-kl.svg" alt="左侧柱状图对比硬独热标签 [1,0,0,0] 与传递近义词层次的教师软分布 [0.62,0.28,0.09,0.01]，右侧曲线对比在 r>1 时跌入负值的原始对数比 −log r 与处处非负且在 r=1 触底为 0 的估计式 r−log r−1" caption="图 3：知识蒸馏中的硬独热标签与教师软分布对比（左），以及强化学习后训练中处处非负的单步 KL 估计式 r − log r − 1（右）" %}

下表汇总了本篇推导的信息论度量、核心性质及其在大模型中的对应场景：

| 度量名称与记号 | 定义公式（离散分布） | 关键数学性质 | 大模型中的典型对应 |
| --- | --- | --- | --- |
| 自信息 $$I(x)$$ | $$-\log p(x)$$ | 必然事件为 $$0$$，独立事件信息量可加 | 单步词元预测的即时惊奇度（单步 NLL） |
| 香农熵 $$H(\mathbf{p})$$ | $$-\sum_{k=1}^K p_k \log p_k$$ | $$0 \le H(\mathbf{p}) \le \log K$$，均匀分布达最大值 | 词表分布固有不确定度、$$\exp H(\mathbf{p})$$ 为分布等效分支数 |
| 交叉熵 $$H(\mathbf{p}, \mathbf{q})$$ | $$-\sum_{k=1}^K p_k \log q_k$$ | $$H(\mathbf{p}, \mathbf{q}) = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$$ | 预训练分类损失、评测困惑度 $$\exp H(\mathbf{p}, \mathbf{q})$$、蒸馏损失 |
| 软目标 Softmax 梯度 | $$\nabla_{\mathbf{z}} H(\mathbf{p}, \mathbf{q}) = \mathbf{q} - \mathbf{p}$$（$$\tau = 1$$） | 对固定于打分 $$\mathbf{z}$$ 的任意软硬目标分布 $$\mathbf{p}$$ 成立 | 标签平滑与知识蒸馏中学生输出层打分的反向梯度 |
| 前向 KL $$D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}_\theta)$$ | $$\sum_{k=1}^K p_k \log(p_k / q_k) \ge 0$$ | 漏掉 $$p_k > 0$$ 区域罚分发散，单峰模型倾向拉宽覆盖 | 最大似然预训练、监督微调与前向知识蒸馏 |
| 反向 KL $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\mathrm{ref}})$$ | $$\sum_{k=1}^K \pi_{\theta,k} \log(\pi_{\theta,k} / \pi_{\mathrm{ref},k}) \ge 0$$ | 踏入 $$\pi_{\mathrm{ref}} = 0$$ 禁区罚分发散，倾向在合理区内寻峰 | RLHF / GRPO 参考策略约束（单步估计 $$r - \log r - 1$$） |

## 参考资料

- Claude E. Shannon，[A Mathematical Theory of Communication](https://ieeexplore.ieee.org/document/6773024)，Bell System Technical Journal，Vol. 27，1948（自信息、香农熵与无损信源编码定理的奠基论文）。
- Thomas M. Cover、Joy A. Thomas，[Elements of Information Theory](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X)（第 2 版），Wiley，2006，第 2 章 Entropy, Relative Entropy, and Mutual Information、第 5.3 节 Optimal Codes（香农熵、KL 散度、吉布斯不等式及前缀码最优平均码长上下界推导）。
- Ian Goodfellow、Yoshua Bengio、Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/)，MIT Press，2016，第 3.13 节 Information Theory（自信息、香农熵以及前向与反向 KL 散度在双峰高斯混合分布上的拟合对比）。
- Geoffrey Hinton、Oriol Vinyals、Jeff Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，arXiv 2015（温度软化教师分布、软标签交叉熵梯度与 $$\tau^2$$ 缩放）。
- John Schulman，[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)，2020；Zhihong Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，arXiv 2024（强化学习后训练中的非负 KL 散度估计器 $$r - \log r - 1$$）。
