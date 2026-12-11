---
title: "大模型的数学基础（九）：最大似然估计"
description: "从固定观测数据反推未知参数出发，推导对数似然与负对数似然损失，手算伯努利分布、分类分布（Softmax 梯度 p-y）与高斯分布的最大似然解，经最大后验估计导出 L2 正则化，最后落到大模型自回归预训练损失、困惑度与监督微调的提示词损失掩码。"
date: 2026-12-11 11:45:00 +0800
tags: [数学, 概率统计]
math: true
series: math
series_order: 9
---

第七篇介绍了伯努利分布、分类分布与高斯分布等常见分布族，当时都假定分布里的参数（如单次通过率 $$p$$、打分向量 $$\mathbf{z}$$ 或位置与尺度参数 $$\mu, \sigma^2$$）已经给定，由此正向计算某个结果出现的概率。第八篇则展示了用样本均值 $$\bar{X}_n$$ 和无偏样本方差 $$S^2$$ 估计总体均值与方差，这套算术统计量适用于待估参数恰好是原始数据期望或方差的情形。

一旦待求参数变成深度神经网络里嵌在几十层矩阵乘法和激活函数背后的数十亿个权重 $$\theta$$，就无法再通过对原始文本词元取算术平均来直接算出权重矩阵。我们需要一条通用的参数估计准则：只要给定任意带参数的概率模型 $$P(D \mid \theta)$$ 以及一批真实观测到的数据 $$D$$，就能把“寻找最契合数据的参数 $$\theta$$”转化为一个可求导的函数极值问题，交给后续的梯度优化算法求解。承担这一桥梁作用的正是最大似然估计（Maximum Likelihood Estimation，简称 MLE），以及引入参数先验约束的最大后验估计（Maximum A Posteriori Estimation，简称 MAP）。

## 概率与似然：固定数据反推参数

先从一次具体的评测记录看起。设代码模型在 $$n = 10$$ 道相互独立的单元测试题上运行完毕，观测到通过的总题数为 $$k = 7$$（对应数据结果 $$D = \{S_{10} = 7\}$$），而该模型的真实单题通过率 $$p \in [0, 1]$$ 未知。

第七篇推导过[二项分布的概率质量函数](/notes/math-07-common-distributions/#eq-binomial) $$P(S_{10} = k \mid p) = \binom{10}{k} p^k (1 - p)^{10 - k}$$。同一个代数算式可以从两个相反的方向来读：

1. 正向算概率（固定参数 $$p$$，变动结果 $$k$$）：若事先已知 $$p = 0.7$$，令 $$k$$ 依次取 $$0, 1, \dots, 10$$，算出的是未来测试可能出现的 $$11$$ 种互斥结果各自的概率，这 $$11$$ 项加起来恒等于 $$1$$。
2. 反向比参数（固定已发生的数据 $$k = 7$$，变动候选参数 $$p$$）：现在测试已经结束，$$k = 7$$ 是既成事实，组合数固定为 $$\binom{10}{7} = 120$$。依次把三个候选参数 $$p = 0.2$$、$$p = 0.5$$ 和 $$p = 0.7$$ 代入 $$120\,p^7 (1 - p)^3$$，比较在哪一个候选参数下，“$$10$$ 题通过 $$7$$ 题”这一观测结果原本出现的概率更高：

$$
\begin{aligned}
p = 0.2:\quad & 120 \times 0.2^7 \times 0.8^3 \approx 0.0008 \\
p = 0.5:\quad & 120 \times 0.5^7 \times 0.5^3 \approx 0.1172 \\
p = 0.7:\quad & 120 \times 0.7^7 \times 0.3^3 \approx 0.2668
\end{aligned}
$$

如果真实通过率只有 $$0.2$$，撞上“$$10$$ 题过 $$7$$ 题”的概率不足千分之一；如果真实通过率是 $$0.7$$，出现这一结果的概率升至 $$26.68\%$$，在所有 $$p \in [0, 1]$$ 中最高。

统计学把这种“固定已观测数据 $$D$$，将数据的概率质量（离散型）或联合概率密度（连续型）看作未知参数 $$\theta$$ 的函数”称为似然函数（Likelihood Function），记作 $$L(\theta; D)$$（数据 $$D$$ 明确时简记为 $$L(\theta)$$）：

$$
L(\theta) = L(\theta; D) = P(D \mid \theta)
$$
{: #eq-likelihood-def }

需要区分似然函数 $$L(\theta)$$ 与关于参数 $$\theta$$ 的概率分布：虽然 $$L(\theta)$$ 与 $$P(D \mid \theta)$$ 写着相同的式子，但 $$P(D \mid \theta)$$ 归一化的方向是“固定 $$\theta$$ 对所有可能数据 $$D$$ 求和（或积分）等于 $$1$$”；一旦固定单一观测结果 $$D$$，转而让 $$\theta$$ 在参数空间里变动，$$L(\theta)$$ 对 $$\theta$$ 求和或积分并不等于 $$1$$。仍以 $$L(p) = 120\,p^7(1 - p)^3$$ 为例，上面三个候选点的似然值相加为 $$0.3848$$；即便对整个连续区间 $$p \in [0, 1]$$ 定积分，曲线下方的总面积也是 $$\int_0^1 120\,p^7(1 - p)^3\,\mathrm{d}p = 1 / 11 \approx 0.0909 \ne 1$$。因此 $$L(\theta_1) > L(\theta_2)$$ 表达的是“参数取 $$\theta_1$$ 比取 $$\theta_2$$ 更能合理生成当前观测数据 $$D$$”，不能读作“$$\theta_1$$ 为真的概率是多少”。

顺着刚才对比候选参数的思路，最大似然估计（MLE）的准则直接定义为：在参数允许的取值集合 $$\Theta$$ 内，挑选令已观测数据似然函数 $$L(\theta)$$ 达到最大值的那个参数作为估计值 $$\hat{\theta}_{\mathrm{MLE}}$$。数学上用符号 $$\arg\max_{\theta \in \Theta} L(\theta)$$ 表示“令 $$L(\theta)$$ 取得最大值的自变量位置 $$\theta$$”（注意区分：$$\max_\theta L(\theta)$$ 返回最大函数值本身如 $$0.2668$$，$$\arg\max_\theta L(\theta)$$ 返回取到该峰值的横坐标如 $$0.7$$）：

$$
\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta \in \Theta} L(\theta) = \arg\max_{\theta \in \Theta} P(D \mid \theta)
$$
{: #eq-mle-def }

## 对数似然与负对数似然损失

实际训练数据 $$D = \{x_1, x_2, \dots, x_n\}$$ 通常由给定参数 $$\theta$$ 下独立同分布（Independent and Identically Distributed，简称 i.i.d.，即各次抽样相互独立且服从同一分布）抽取的 $$n$$ 条样本组成。按第六篇的[条件独立乘积规则](/notes/math-06-probability-basics/#eq-cond-indep)，整批数据的联合似然函数拆成 $$n$$ 个单样本概率（或密度）的连乘积：

$$
L(\theta) = \prod_{i=1}^{n} P(x_i \mid \theta)
$$
{: #eq-iid-likelihood }

直接对[式](#eq-iid-likelihood)的连乘积求导和数值计算会遇到两道障碍：一是 $$n$$ 个因式相乘的导数按乘积法则展开会变成 $$n$$ 项之和，每一项里还留着 $$n - 1$$ 个因式相乘；二是第六篇算过的[长连乘浮点数下溢](/notes/math-06-probability-basics/#eq-log-prob-sum)，几千个小于 $$1$$ 的概率连乘后会直接跌破双精度浮点数的最小正数下界（约 $$10^{-308}$$）变成 `0.0`，令梯度彻底丢失。

为把连乘转化为求和且不改变极值点位置，我们对 $$L(\theta) > 0$$ 取自然对数，定义对数似然函数（Log-Likelihood Function）$$\ell(\theta) = \log L(\theta)$$。因为自然对数在 $$(0, +\infty)$$ 上的导数为 $$1 / u > 0$$，函数严格单调递增，所以对任意两个参数都有 $$L(\theta_1) > L(\theta_2) \iff \log L(\theta_1) > \log L(\theta_2)$$。取对数只压缩纵轴高度，极值点所在的横坐标 $$\hat{\theta}_{\mathrm{MLE}}$$ 丝毫不变，而对数运算法则 $$\log(ab) = \log a + \log b$$ 则把 $$n$$ 项连乘拆成了干净的 $$n$$ 项求和：

$$
\ell(\theta) = \log L(\theta) = \sum_{i=1}^{n} \log P(x_i \mid \theta)
$$
{: #eq-log-likelihood }

进一步与神经网络的优化惯例对齐：机器学习中的梯度下降法习惯统一写成“沿斜坡往下走，最小化某个损失函数”（$$\arg\min$$ 表示令目标函数取最小值的参数位置）。给对数似然 $$\ell(\theta)$$ 乘上 $$-1$$，原来的波峰就被上下翻转成了同一横坐标处的波谷。这个目标函数称为负对数似然损失（Negative Log-Likelihood Loss，简称 NLL），记作 $$\mathcal{L}_{\mathrm{NLL}}(\theta) = -\ell(\theta)$$（工程实现中常再除以样本数 $$n$$ 求平均，正数缩放同样不改变最小值点的位置）：

$$
\begin{aligned}
\hat{\theta}_{\mathrm{MLE}} &= \arg\max_{\theta \in \Theta} \ell(\theta) \\
&= \arg\min_{\theta \in \Theta} \!\left(-\sum_{i=1}^{n} \log P(x_i \mid \theta)\right)
\end{aligned}
$$
{: #eq-nll-equiv }

用[式](#eq-log-likelihood)把第一节的测试通过率问题完整解出来。设观测到 $$n$$ 次独立伯努利试验记录 $$x_1, \dots, x_n \in \{0, 1\}$$，其中共有 $$k = \sum_{i=1}^n x_i$$ 次通过（取 $$1$$）和 $$n - k$$ 次未通过（取 $$0$$），先设 $$0 < k < n$$，分三步求 $$\hat{p}_{\mathrm{MLE}}$$：

1. 写出对数似然函数：将第七篇的[伯努利质量函数](/notes/math-07-common-distributions/#eq-bernoulli) $$P(x_i \mid p) = p^{x_i}(1 - p)^{1 - x_i}$$ 代入[式](#eq-log-likelihood)，把指数提到对数前面并按全样本求和（若从二项分布 $$120\,p^7(1-p)^3$$ 出发，取对数后仅多出一项不含 $$p$$ 的常数 $$\log\binom{n}{k}$$，下一步对 $$p$$ 求导时同样直接消去）：

   $$
   \begin{aligned}
   \ell(p) &= \sum_{i=1}^{n} \bigl[x_i \log p + (1 - x_i)\log(1 - p)\bigr] \\
   &= k \log p + (n - k)\log(1 - p)
   \end{aligned}
   $$
   {: #eq-bernoulli-ll }

2. 对参数 $$p \in (0, 1)$$ 求一阶导数并令其等于 $$0$$：利用 $$(\log p)' = 1 / p$$ 以及复合函数求导 $$[\log(1 - p)]' = -1 / (1 - p)$$，得

   $$
   \frac{\mathrm{d}\ell(p)}{\mathrm{d}p} = \frac{k}{p} - \frac{n - k}{1 - p} = 0
   $$

   等式两边同乘正数 $$p(1 - p)$$ 去分母，化简为 $$k(1 - p) - (n - k)p = k - np = 0$$，解出唯一驻点 $$\hat{p} = k / n$$。

3. 用二阶导数核对极值方向：对一阶导数再求一次导，得

   $$
   \frac{\mathrm{d}^2 \ell(p)}{\mathrm{d}p^2} = -\frac{k}{p^2} - \frac{n - k}{(1 - p)^2} < 0
   $$

   在 $$(0, 1)$$ 区间内两项均为负，说明 $$\ell(p)$$ 处处向下弯曲（对应负对数似然 $$-\ell(p)$$ 的二阶导恒正，是一条只有一个谷底的光滑碗状曲线），驻点必为全局唯一最大值点（当 $$k = n$$ 或 $$k = 0$$ 的边界情形时，$$L(p) = p^n$$ 或 $$(1 - p)^n$$ 在 $$[0, 1]$$ 上单调，最大值分别落在 $$1$$ 或 $$0$$，结果同样符合 $$k / n$$）：

$$
\hat{p}_{\mathrm{MLE}} = \frac{k}{n} = \frac{1}{n}\sum_{i=1}^{n} x_i
$$
{: #eq-bernoulli-mle }

代入 $$n = 10,\; k = 7$$，即得 $$\hat{p}_{\mathrm{MLE}} = 0.7$$。下图 1 并列展示了原似然曲线 $$L(p)$$ 在 $$p = 0.7$$ 处的波峰，以及取负对数后 $$-\ell(p)$$ 在同一横坐标 $$p = 0.7$$ 处的波谷。

{% include figure.html src="/assets/images/math-09-maximum-likelihood-estimation/01-likelihood-loglikelihood.svg" alt="左侧展示 n=10、k=7 的似然曲线 L(p) 在 p=0.7 达到峰值 0.267（附 k=2 在 p=0.2 的对照虚线），右侧展示负对数似然曲线 −ℓ(p) 在同一横坐标 p=0.7 处落入唯一谷底 6.11" caption="图 1：似然函数 L(p) 的波峰（左）与负对数似然损失 −ℓ(p) 在同一参数位置 p̂ = 0.7 处的波谷（右）" %}

## 分类分布与高斯分布的最大似然解

掌握了“列对数似然、翻转为负对数似然损失、再对参数求导”的标准流程后，下面直接推导深度学习中最核心的两类输出层损失：离散多分类任务的 Softmax 负对数似然，以及连续数值回归任务的高斯负对数似然。

### 分类分布与 Softmax 损失梯度

考虑单条 $$K$$ 分类样本，其真实类别记为下标 $$y^* \in \{1, \dots, K\}$$，对应的独热标签向量为 $$\mathbf{y} = [y_1, \dots, y_K]^\top$$（仅第 $$y^*$$ 个分量为 $$1$$，其余 $$K - 1$$ 个分量全为 $$0$$）。神经网络最后一层输出未归一化的实数打分向量 $$\mathbf{z} = [z_1, \dots, z_K]^\top \in \mathbb{R}^K$$，经第七篇的 [Softmax 函数](/notes/math-07-common-distributions/#eq-softmax)映射为预测分类分布 $$p_k = e^{z_k} / \sum_{j=1}^K e^{z_j}$$。

将第七篇的[分类分布独热乘幂式](/notes/math-07-common-distributions/#eq-categorical) $$P(\mathbf{y} \mid \mathbf{p}) = \prod_{k=1}^K p_k^{y_k}$$ 代入单样本负对数似然 $$\ell_{\mathrm{NLL}}(\mathbf{z}) = -\log P(\mathbf{y} \mid \mathbf{p})$$：

$$
\ell_{\mathrm{NLL}}(\mathbf{z}) = -\log\!\left(\prod_{k=1}^{K} p_k^{y_k}\right) = -\sum_{k=1}^{K} y_k \log p_k = -\log p_{y^*}
$$
{: #eq-categorical-nll }

因为所有非真实类别的 $$y_k = 0$$，求和号里 $$K - 1$$ 项全部消为零，最终损失只剩下一项 $$-\log p_{y^*}$$，即只看模型分给真实类别 $$y^*$$ 的那一个概率值：若模型完全猜准（$$p_{y^*} = 1$$），损失为 $$-\log 1 = 0$$；若 $$p_{y^*}$$ 跌向 $$0^+$$，$$-\log p_{y^*} \to +\infty$$，模型因漏判正确答案受到急剧增大的惩罚。

由于 $$-\log p_{y^*}$$ 表面上只写出了真实类别的概率 $$p_{y^*}$$，反向传播时那些错误类别的打分 $$z_k$$（$$k \ne y^*$$）会不会收不到梯度？把 $$p_{y^*} = e^{z_{y^*}} / \sum_{j=1}^K e^{z_j}$$ 代回[式](#eq-categorical-nll)，先按 $$\log(a / b) = \log a - \log b$$ 把分子与分母拆开，再对任意第 $$k$$ 个打分 $$z_k$$ 求偏导：

1. 拆开分子与归一化分母：

   $$
   \ell_{\mathrm{NLL}}(\mathbf{z}) = -z_{y^*} + \log\!\left(\sum_{j=1}^{K} e^{z_j}\right)
   $$
   {: #eq-logsumexp-loss }

   所有错误类别的打分 $$z_k$$ 都留在第二项的对数求和分母里，它们一旦变大就会撑大分母、挤占真实类别的概率，因此同样会影响损失。

2. 分别求右边两项对任意分量 $$z_k$$（$$k = 1, \dots, K$$）的偏导数：
   - 第一项 $$-z_{y^*}$$：当求导下标恰好是真实类别（$$k = y^*$$）时导数为 $$-1$$；当 $$k \ne y^*$$ 时导数为 $$0$$。对照独热向量 $$\mathbf{y}$$ 的定义，这两种情况合起来正好就是 $$-y_k$$。
   - 第二项 $$\log\bigl(\sum_{j=1}^K e^{z_j}\bigr)$$：记内层总和为 $$Z = \sum_{j=1}^K e^{z_j}$$，按第五篇的[复合函数链式法则](/notes/math-05-chain-rule-matrix-calculus/#eq-chain-1d)，外层对数导数为 $$1 / Z$$，内层求和里只有 $$j = k$$ 那一项含 $$z_k$$、导数为 $$e^{z_k}$$，两者相乘得 $$e^{z_k} / \sum_{j=1}^K e^{z_j} = p_k$$。

3. 把两项偏导数相加，复杂指数与分母全部约化为“预测概率减去真实独热标签”：

$$
\frac{\partial \ell_{\mathrm{NLL}}(\mathbf{z})}{\partial z_k} = p_k - y_k, \qquad \nabla_{\mathbf{z}} \ell_{\mathrm{NLL}}(\mathbf{z}) = \mathbf{p} - \mathbf{y}
$$
{: #eq-softmax-nll-grad }

代入第七篇的三分类算例 $$\mathbf{z} = [2.0, 1.0, -1.0]^\top$$（Softmax 概率为 $$\mathbf{p} \approx [0.705, 0.260, 0.035]^\top$$），设真实类别为第 $$2$$ 类（$$\mathbf{y} = [0, 1, 0]^\top$$），当前损失为 $$-\log 0.260 \approx 1.35$$，梯度向量一步算出为

$$
\nabla_{\mathbf{z}} \ell_{\mathrm{NLL}} = \begin{bmatrix} 0.705 - 0 \\ 0.260 - 1 \\ 0.035 - 0 \end{bmatrix} = \begin{bmatrix} +0.705 \\ -0.740 \\ +0.035 \end{bmatrix}
$$

按第四篇[沿负梯度方向更新](/notes/math-04-derivatives-gradients/#ref-grad-descent-dir) $$\mathbf{z} \leftarrow \mathbf{z} - \eta(\mathbf{p} - \mathbf{y})$$（$$\eta > 0$$ 为步长）：真实类别 $$z_2$$ 的梯度为 $$-0.740 < 0$$，减去负号后 $$z_2$$ 被大幅向上抬高；两个错误类别的梯度等于各自抢占的概率 $$+p_k$$，抢占了 $$70.5\%$$ 概率的错误高分项 $$z_1$$ 被重重向下压低，而原本就只占 $$3.5\%$$ 的 $$z_3$$ 仅做微小下调（见下图 2）。此外，整个梯度向量的各分量之和恒为 $$\sum_{k=1}^K (p_k - y_k) = 1 - 1 = 0$$，抬高真实类打分的幅度恰好等于所有错误类被压低的幅度总和。

{% include figure.html src="/assets/images/math-09-maximum-likelihood-estimation/02-softmax-nll-gradient.svg" alt="左侧展示单样本分类损失 −log p 随真实类预测概率从 1 降向 0 时由 0 陡升发散，右侧展示三分类算例在真实类为第 2 类时的梯度条 p−y：错误高分类 +0.705、真实类 −0.740、错误低分类 +0.035" caption="图 2：单样本分类负对数似然曲线 −log p（左），以及三分类 Softmax 输出层梯度 p − y 的更新方向分解（右）" %}

### 高斯分布的最大似然解与均方误差损失

再看连续实数观测数据 $$x_1, \dots, x_n \in \mathbb{R}$$，假设它们独立同分布地采自一元高斯分布 $$\mathcal{N}(\mu, \sigma^2)$$，均值 $$\mu \in \mathbb{R}$$ 与方差 $$v = \sigma^2 > 0$$ 均未知（直接把方差记作整体参数 $$v$$ 求导，可以省去根号换算）。

取第七篇的[一元高斯密度函数](/notes/math-07-common-distributions/#eq-gaussian-1d) $$f(x_i \mid \mu, v) = (2\pi v)^{-1/2}\exp\bigl(-\frac{(x_i - \mu)^2}{2v}\bigr)$$。先对单个样本取负对数：乘积拆成两项，$$(2\pi v)^{-1/2}$$ 取负对数得 $$\frac{1}{2}\log(2\pi v)$$，指数项 $$\exp(\cdot)$$ 与对数直接抵消得 $$\frac{(x_i - \mu)^2}{2v}$$。对全部 $$n$$ 个样本求和，得到高斯分布的负对数似然函数：

$$
\mathcal{L}_{\mathrm{NLL}}(\mu, v) = \frac{n}{2}\log(2\pi v) + \frac{1}{2v}\sum_{i=1}^{n} (x_i - \mu)^2
$$
{: #eq-gaussian-nll }

求闭式极值前先看[式](#eq-gaussian-nll)对回归任务的含义。假设用神经网络 $$f_\theta(\mathbf{u}_i)$$ 根据输入特征 $$\mathbf{u}_i$$ 预测连续目标值 $$x_i$$，把网络输出作为高斯均值 $$\mu_i = f_\theta(\mathbf{u}_i)$$，并假设观测噪声方差 $$v = \sigma^2$$ 是与 $$\theta$$ 无关的固定正常数。此时[式](#eq-gaussian-nll)第一项 $$\frac{n}{2}\log(2\pi\sigma^2)$$ 和第二项前面的正系数 $$\frac{1}{2\sigma^2}$$ 都不含网络参数 $$\theta$$，对 $$\theta$$ 最小化负对数似然完全等价于最小化残差平方和 $$\sum_{i=1}^n \bigl(x_i - f_\theta(\mathbf{u}_i)\bigr)^2$$。这从同一条原理上解释了机器学习里两套损失函数的分工：连续回归任务常用的均方误差损失（MSE）对应高斯分布假设下的最大似然估计，离散分类任务常用的 $$-\log p_{y^*}$$ 对应分类分布假设下的最大似然估计。

回到总体参数 $$(\mu, v)$$ 的求解，分别对[式](#eq-gaussian-nll)求关于 $$\mu$$ 和 $$v$$ 的偏导数并令其为 $$0$$：

1. 对均值 $$\mu$$ 求偏导：只有第二项含 $$\mu$$，内层导数 $$\frac{\partial}{\partial \mu}(x_i - \mu)^2 = -2(x_i - \mu)$$ 与分母上的 $$2$$ 约掉：

   $$
   \frac{\partial \mathcal{L}_{\mathrm{NLL}}}{\partial \mu} = -\frac{1}{v}\sum_{i=1}^{n} (x_i - \mu) = 0
   $$

   因 $$v > 0$$，化简得 $$\sum_{i=1}^n x_i - n\mu = 0$$，解得 $$\hat{\mu}_{\mathrm{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}$$。

2. 对方差 $$v$$ 求偏导：把刚解出的 $$\mu = \bar{x}$$ 代入[式](#eq-gaussian-nll)，利用 $$\log(2\pi v) = \log(2\pi) + \log v$$，由 $$(\log v)' = 1 / v$$ 和 $$(v^{-1})' = -v^{-2}$$ 得

   $$
   \frac{\partial \mathcal{L}_{\mathrm{NLL}}}{\partial v} = \frac{n}{2v} - \frac{1}{2v^2}\sum_{i=1}^{n} (x_i - \bar{x})^2 = 0
   $$

   等式两边同乘 $$2v^2$$，移项即得高斯分布两个参数的最大似然闭式解：

$$
\hat{\mu}_{\mathrm{MLE}} = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad \hat{\sigma}_{\mathrm{MLE}}^2 = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^2
$$
{: #eq-gaussian-mle }

对照第八篇推导的[无偏样本方差公式](/notes/math-08-expectation-variance-estimation/#eq-unbiased-var)可以看到，高斯分布最大似然估计出的方差 $$\hat{\sigma}_{\mathrm{MLE}}^2$$ 分母是 $$n$$ 而不是 $$n - 1$$，其期望等于 $$\frac{n - 1}{n}\sigma^2$$。例如测得 $$n = 4$$ 次响应耗时 $$[1.8, 2.0, 2.1, 2.5]$$ 秒（均值 $$\bar{x} = 2.1$$ 秒），最大似然方差除以 $$4$$ 算出 $$0.065\text{ 秒}^2$$，无偏样本方差除以 $$3$$ 算出约 $$0.0867\text{ 秒}^2$$。这说明最大似然估计在有限样本下并不总是无偏估计；不过当样本量 $$n \to \infty$$ 时，系数 $$(n - 1) / n \to 1$$，该偏差会随样本量增大而自然消退。

## 最大后验估计：先验如何变成正则化项

纯粹依赖最大似然估计在样本量很少或模型参数极多时会暴露明显缺陷。假设拿一个新模型只测了 $$n = 3$$ 道题，恰好 $$3$$ 道全对（$$k = 3$$），代入[式](#eq-bernoulli-mle)会给出 $$\hat{p}_{\mathrm{MLE}} = 3 / 3 = 1.0$$，断言该模型此后永远不可能答错任何题目。放到拥有数亿乃至数十亿参数 $$\boldsymbol{\theta} \in \mathbb{R}^M$$ 的神经网络里，如果训练语料有限，单纯最大化训练数据的似然会让优化器把部分权重推到极大的绝对值，强行死记硬背训练集里的偶然噪声，导致在未见过的新样本上预测变差（这种现象称为过拟合，Overfitting）。

症结在于最大似然只考核“参数 $$\boldsymbol{\theta}$$ 拟合当前观测数据 $$D$$ 有多好”，完全不管参数 $$\boldsymbol{\theta}$$ 本身是否处于合理区间（例如第七篇初始化分析指出，稳定神经网络的权重应当聚集在 $$0$$ 附近，不应出现几十上百的极端数值）。要把“看到数据之前对参数合理范围的先验认识”融合进来，只需把参数 $$\boldsymbol{\theta}$$ 也视为随机变量，调用第六篇的[贝叶斯定理](/notes/math-06-probability-basics/#eq-bayes)：用参数先验分布 $$P(\boldsymbol{\theta})$$（看到数据前参数的分布规律）乘上数据似然 $$P(D \mid \boldsymbol{\theta})$$，再除以边缘数据概率 $$P(D)$$，得到给定数据后参数的后验分布 $$P(\boldsymbol{\theta} \mid D)$$：

$$
P(\boldsymbol{\theta} \mid D) = \frac{P(D \mid \boldsymbol{\theta})\,P(\boldsymbol{\theta})}{P(D)}
$$
{: #eq-bayes-param }

一旦观测数据 $$D$$ 给定，分母 $$P(D)$$ 就是不含 $$\boldsymbol{\theta}$$ 的固定正常数。最大后验估计（MAP）的准则定义为挑选令后验概率 $$P(\boldsymbol{\theta} \mid D)$$ 最大的参数 $$\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$$。略去正分母 $$P(D)$$ 并与第二节一样取负对数翻转极值方向，乘积立刻拆成两项损失之和：

$$
\begin{aligned}
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} &= \arg\max_{\boldsymbol{\theta}} \bigl[P(D \mid \boldsymbol{\theta})\,P(\boldsymbol{\theta})\bigr] \\
&= \arg\min_{\boldsymbol{\theta}} \bigl[-\log P(D \mid \boldsymbol{\theta}) - \log P(\boldsymbol{\theta})\bigr]
\end{aligned}
$$
{: #eq-map-def }

[式](#eq-map-def)方括号里的第一项 $$-\log P(D \mid \boldsymbol{\theta})$$ 正是前面的负对数似然损失 $$\mathcal{L}_{\mathrm{NLL}}(\boldsymbol{\theta})$$；若先验 $$P(\boldsymbol{\theta})$$ 在有界区间上取处处相等的均匀分布，第二项 $$-\log P(\boldsymbol{\theta})$$ 为常数，MAP 就退化回 MLE。

现在给神经网络的每一个权重分量 $$\theta_j$$（$$j = 1, \dots, M$$）赋予相互独立的零均值高斯先验 $$\theta_j \sim \mathcal{N}(0, \tau^2)$$（先验标准差 $$\tau > 0$$ 控制允许权重偏离 $$0$$ 的典型宽度），看第二项 $$-\log P(\boldsymbol{\theta})$$ 会变成什么形式：

1. 按独立性把 $$M$$ 个零均值高斯密度连乘起来：

   $$
   P(\boldsymbol{\theta}) = \prod_{j=1}^{M} \frac{1}{\sqrt{2\pi}\,\tau}\exp\!\left(-\frac{\theta_j^2}{2\tau^2}\right)
   $$

2. 取负对数把连乘拆成求和：

   $$
   -\log P(\boldsymbol{\theta}) = \frac{M}{2}\log(2\pi\tau^2) + \frac{1}{2\tau^2}\sum_{j=1}^{M} \theta_j^2
   $$

3. 第一项 $$\frac{M}{2}\log(2\pi\tau^2)$$ 不含待优化参数 $$\boldsymbol{\theta}$$，求最小值时可直接省去；第二项里的平方和 $$\sum_{j=1}^M \theta_j^2$$ 恰好是第二篇定义的向量欧氏范数平方 $$\lVert \boldsymbol{\theta} \rVert_2^2$$。记正常数 $$\lambda = 1 / \tau^2$$，代入[式](#eq-map-def)即得

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min_{\boldsymbol{\theta}} \!\left[\mathcal{L}_{\mathrm{NLL}}(\boldsymbol{\theta}) + \frac{\lambda}{2}\lVert \boldsymbol{\theta} \rVert_2^2\right]
$$
{: #eq-map-l2 }

机器学习里把在训练损失后面附加参数欧氏范数平方惩罚项 $$\frac{\lambda}{2}\lVert \boldsymbol{\theta} \rVert_2^2$$ 的做法称为 L2 正则化（L2 Regularization）。由第四篇求出的[平方范数梯度](/notes/math-04-derivatives-gradients/#eq-grad-l2) $$\nabla_{\boldsymbol{\theta}}\bigl(\frac{\lambda}{2}\lVert \boldsymbol{\theta} \rVert_2^2\bigr) = \lambda\boldsymbol{\theta}$$，每一步负梯度更新都会给每个权重多减一项 $$\eta\lambda\theta_j$$，把权重按当前数值比例往 $$0$$ 收缩，对应大模型优化器里的权重衰减（Weight Decay）。

[式](#eq-map-l2)把正则化系数 $$\lambda = 1 / \tau^2$$ 的统计意义讲得十分清楚：先验分布越窄（$$\tau$$ 越小，越确信权重应当紧贴 $$0$$），$$\lambda$$ 就越大，对大权重的惩罚越重；先验越平缓（$$\tau \to +\infty$$），$$\lambda \to 0$$，约束随之解除。拿单参数标量算例核对（对应下图 3）：设数据负对数似然为 $$2(\theta - 2)^2$$（单独求最小得 $$\hat{\theta}_{\mathrm{MLE}} = 2.0$$），赋予标准正态先验 $$\theta \sim \mathcal{N}(0, 1^2)$$（$$\lambda = 1$$，惩罚项为 $$\frac{1}{2}\theta^2$$），总目标函数 $$2(\theta - 2)^2 + \frac{1}{2}\theta^2$$ 求导令 $$4(\theta - 2) + \theta = 5\theta - 8 = 0$$，解得 $$\hat{\theta}_{\mathrm{MAP}} = 1.6$$，极值位置被零均值先验从 $$2.0$$ 向 $$0$$ 拉回了一截；而当数据样本量成倍增加、数据损失项系数远大于 $$\lambda$$ 时，数据证据又会自然压倒先验。

{% include figure.html src="/assets/images/math-09-maximum-likelihood-estimation/03-map-gaussian-prior.svg" alt="左侧展示概率视角下零均值高斯先验 N(0,1) 与峰值在 2.0 的似然相乘后将后验峰值拉至 1.6，右侧展示取负对数后数据 NLL 抛物线与 L2 正则抛物线相加在同一位置 1.6 处达到总损失谷底" caption="图 3：零均值高斯先验下的最大后验估计（左）与附加 L2 正则项的总损失极小化（右）严格等价" %}

## 在大模型里

### 自回归预训练损失与困惑度

把第六篇的[自回归概率链式分解](/notes/math-06-probability-basics/#eq-ar-lm)与本篇的最大似然准则拼合在一起，就能直接导出 GPT、LLaMA、Qwen 等自回归语言模型的预训练损失函数。

给定语料库中一条长度为 $$T$$ 的词元序列 $$x_{1:T} = (x_1, x_2, \dots, x_T)$$，按概率链式法则，模型参数 $$\theta$$ 赋予整条序列的对数似然精确拆解为逐个位置的条件对数概率之和：

$$
\log P_\theta(x_1, x_2, \dots, x_T) = \sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, \dots, x_{t-1})
$$

在第 $$t$$ 步，Transformer 读取前缀 $$x_{<t} = (x_1, \dots, x_{t-1})$$，经输出投影层算出词表维度的打分向量 $$\mathbf{z}^{(t)} \in \mathbb{R}^V$$，再通过 Softmax 转成 $$V$$ 元分类分布，其中分给真实下一个词元 $$x_t$$ 的概率正是 $$P_\theta(x_t \mid x_{<t}) = \mathrm{Softmax}(\mathbf{z}^{(t)})_{x_t}$$。取负号并除以序列长度 $$T$$ 做长度归一化，就得到自回归预训练的标准损失函数：

$$
\mathcal{L}_{\mathrm{LM}}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})
$$
{: #eq-ar-mle-loss }

由此可见，大语言模型预训练时每一步做“预测下一个词元”并计算分类负对数似然，并不是人为拼凑的替代任务：依据概率链式法则，在语料库上最小化逐词平均损失[式](#eq-ar-mle-loss)，在数学上严格等价于对整篇文档的联合概率分布做最大似然估计。反向传播时，每个位置 $$t$$ 传回输出层打分向量 $$\mathbf{z}^{(t)}$$ 的梯度直接套用[式](#eq-softmax-nll-grad)即为 $$\mathbf{p}^{(t)} - \mathbf{y}^{(t)}$$：把真实词元 $$x_t$$ 的打分往上拉，同时把其余 $$V - 1$$ 个候选词的打分按它们当前分得的概率比例往下压。

跟踪预训练进度时，单看自然对数尺度的损失数值（例如 $$\mathcal{L}_{\mathrm{LM}} = 2.3026$$）不够直观。设想一个理想参照情形：若模型在每个位置都在 $$k$$ 个等可能的候选词之间拿捏不定（给包含真实词在内的 $$k$$ 个词各分 $$1 / k$$ 的概率），则每步的负对数似然都是 $$-\log(1 / k) = \log k$$，序列平均损失 $$\mathcal{L}_{\mathrm{LM}} = \log k$$。两边取自然指数反解出这个等效候选分支数 $$k = \exp(\mathcal{L}_{\mathrm{LM}})$$，就定义为语言模型的困惑度（Perplexity，简称 PPL）：

$$
\mathrm{PPL} = \exp\bigl(\mathcal{L}_{\mathrm{LM}}(\theta)\bigr) = \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})\right)
$$
{: #eq-perplexity }

以词表大小 $$V = 151936$$ 的模型核对三个基准刻度：未经训练的随机均匀猜测每步概率为 $$1 / V$$，损失 $$\mathcal{L}_{\mathrm{LM}} = \log 151936 \approx 11.93$$，困惑度 $$\mathrm{PPL} = 151936$$（每步相当于在整张词表里盲猜）；训练后当平均损失降到 $$2.3026$$ 时，困惑度降为 $$e^{2.3026} \approx 10.0$$（平均每步的不确定度缩窄到相当于在 $$10$$ 个等可能词里挑选）；若每步都能以概率 $$1$$ 锁定唯一真词，损失为 $$0$$，困惑度达到理论下界 $$e^0 = 1$$。

### 监督微调的条件最大似然与提示词损失掩码

预训练结束后进入监督微调（Supervised Fine-Tuning，简称 SFT）阶段，每条训练样本由用户提示词 $$c = (x_1, \dots, x_m)$$ 与示范回复 $$y = (x_{m+1}, \dots, x_T)$$ 拼接而成。SFT 训练时会将提示词区间 $$t = 1, \dots, m$$ 的标签用掩码屏蔽掉，只对回复区间的词元累加损失。这一做法同样来自最大似然估计的目标差异：

部署对话模型时，用户提示词 $$c$$ 是外部给定的已知条件，微调的目标并不是让模型去拟合“用户会怎样提问”的边缘分布 $$P_\theta(c)$$，而是给定提示词 $$c$$ 后最大化示范回复 $$y$$ 的条件似然 $$P_\theta(y \mid c)$$。将条件概率链式法则作用在 $$P_\theta(x_{m+1}, \dots, x_T \mid x_1, \dots, x_m)$$ 上取负对数平均，求和下标自然从第 $$m + 1$$ 个位置开始：

$$
\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{T - m}\sum_{t=m+1}^{T} \log P_\theta(x_t \mid x_1, \dots, x_{t-1})
$$
{: #eq-sft-mask-loss }

在[式](#eq-sft-mask-loss)中，提示词 $$x_1, \dots, x_m$$ 依然完整保留在每个回复词元的条件上下文 $$x_1, \dots, x_{t-1}$$ 里参与前向注意力计算，只是不计入外层的负对数似然求和，从而把全序列联合最大似然切换成了条件最大似然 $$\arg\max_\theta P_\theta(y \mid c)$$。与此同时，SFT 数据集规模通常只有数千至数十万条，远小于模型参数量，因此微调时普遍配合权重衰减（例如取系数 $$0.01$$ 或 $$0.1$$），相当于第四节的高斯先验约束，防止权重在少量示范样本上剧烈偏移而破坏预训练学到的通用表征。

下表汇总了本篇推导的核心估计准则、各分布下的闭式解或损失函数，以及它们在大模型中的对应角色：

| 估计准则与分布模型 | 目标函数或闭式解 | 关键数学性质 | 大模型中的典型对应 |
| --- | --- | --- | --- |
| 最大似然与负对数似然 | $$\hat{\theta}_{\mathrm{MLE}} = \arg\min_\theta \bigl[-\sum_{i=1}^n \log P(x_i \mid \theta)\bigr]$$ | $$\log$$ 单调保极值点，连乘转求和防下溢 | 把概率建模统一转化为损失极小化 |
| 伯努利分布 MLE | $$\hat{p}_{\mathrm{MLE}} = k / n = \frac{1}{n}\sum_{i=1}^n x_i$$ | 二阶导恒负，唯一全局极值等于样本均值 | 二值评测通过率估计、二分类损失推导 |
| 分类分布与 Softmax | $$\ell_{\mathrm{NLL}} = -\log p_{y^*}$$，$$\nabla_{\mathbf{z}}\ell_{\mathrm{NLL}} = \mathbf{p} - \mathbf{y}$$ | 梯度等于预测概率减独热标签，分量和为 $$0$$ | 词表输出层损失与反向传播起始梯度 |
| 高斯分布 MLE | $$\hat{\mu}_{\mathrm{MLE}} = \bar{x}$$，$$\hat{\sigma}_{\mathrm{MLE}}^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2$$ | 等方差下对 $$\mu$$ 求 MLE 等价于最小化 MSE | 连续数值回归头均方误差损失的统计来源 |
| 高斯先验下的 MAP | $$\arg\min_{\boldsymbol{\theta}} \bigl[\mathcal{L}_{\mathrm{NLL}}(\boldsymbol{\theta}) + \frac{\lambda}{2}\lVert \boldsymbol{\theta} \rVert_2^2\bigr]$$（$$\lambda = 1/\tau^2$$） | 零均值高斯先验精确转化为 L2 范数惩罚 | 优化器权重衰减（Weight Decay）防过拟合 |
| 序列与条件序列 MLE | $$\mathcal{L}_{\mathrm{LM}} = -\frac{1}{T}\sum_{t=1}^T \log P_\theta(x_t \mid x_{<t})$$，$$\mathrm{PPL} = e^{\mathcal{L}_{\mathrm{LM}}}$$ | 链式法则把整段联合似然拆为逐词损失平均 | 自回归预训练、困惑度评测与 SFT 提示词掩码 |

## 参考资料

- Larry Wasserman，[All of Statistics: A Concise Course in Statistical Inference](https://link.springer.com/book/10.1007/978-0-387-21736-9)，Springer，2004，第 9 章 Parametric Inference（似然函数、对数似然与最大似然估计的系统性质）。
- Joseph K. Blitzstein、Jessica Hwang，[Introduction to Probability](https://projects.iq.harvard.edu/stat110/home)（第 2 版），CRC Press，2019，第 8.4 节 Bayesian Inference and MAP（先验、后验与最大后验估计）。
- Marc Peter Deisenroth、A. Aldo Faisal、Cheng Soon Ong，[Mathematics for Machine Learning](https://mml-book.github.io/)，Cambridge University Press，2020，第 8.2 节 Parameter Estimation（最大似然估计、最大后验估计与正则化的等价推导）、第 9.2 节 Parameter Estimation in Linear Regression。
- Ian Goodfellow、Yoshua Bengio、Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/)，MIT Press，2016，第 5.5 节 Maximum Likelihood Estimation、第 5.6 节 Bayesian Statistics、第 6.2.2 节 Output Units for Discrete and Gaussian Output Distributions（Softmax 对数似然梯度 $$\mathbf{p} - \mathbf{y}$$ 与高斯输出层 MSE 推导）。
