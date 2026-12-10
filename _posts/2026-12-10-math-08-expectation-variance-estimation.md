---
title: "大模型的数学基础（八）：期望、方差与估计"
description: "从服务响应耗时的重心算起，依次推导期望的线性性质、方差与协方差、样本均值的标准误、无偏样本方差除以 n-1 的来由，并落到大模型里的归一化层、小批次随机梯度与强化学习基线减方差。"
date: 2026-12-10 11:36:00 +0800
tags: [数学, 概率统计]
math: true
series: math
series_order: 8
---

上一篇用概率质量函数（PMF）和概率密度函数（PDF）完整描述了一个随机变量的取值规律。但实际分析和训练模型时，很多问题不需要也不可能盯住整条分布曲线：比较两台推理服务器谁的平均延迟更低、检查隐藏层向量穿过几十层权重后数值幅度有没有失控，或者在 $$151936^{200}$$ 种可能回复里靠十几次采样评估模型得分，都需要先用一两个核心数字概括出整个分布的“中心位置”和“波动幅度”，再弄清楚怎样仅凭有限个观测样本去估计未知的总体特征。

概括分布中心与波动幅度的数字特征分别是数学期望（Expectation）与方差（Variance）；用有限样本去逼近总体特征的理论基础则是无偏估计、大数定律与蒙特卡洛估计。

## 期望与期望的线性性质

先看一个具体的线上统计例子。设问答服务处理一条请求的耗时 $$X$$（单位：秒）有三种情况：命中前缀缓存耗时 $$1$$ 秒（概率 $$0.5$$），常规生成耗时 $$2$$ 秒（概率 $$0.3$$），长文本生成耗时 $$5$$ 秒（概率 $$0.2$$）。如果连续处理 $$1000$$ 条请求，按概率比例大约会出现 $$500$$ 次 $$1$$ 秒、$$300$$ 次 $$2$$ 秒和 $$200$$ 次 $$5$$ 秒，总耗时约为 $$500 \times 1 + 300 \times 2 + 200 \times 5 = 2100$$ 秒，分摊到单条请求上的长期平均耗时为

$$
\frac{500 \times 1 + 300 \times 2 + 200 \times 5}{1000} = 1 \times 0.5 + 2 \times 0.3 + 5 \times 0.2 = 2.1\text{ 秒}
$$

注意如果把 $$1, 2, 5$$ 三个数值直接相加除以 $$3$$，算出的算术平均是 $$8 / 3 \approx 2.67$$ 秒，偏高的原因是它把只占 $$20\%$$ 的 $$5$$ 秒与占 $$50\%$$ 的 $$1$$ 秒当成了等权重。只有拿每个可能取值乘上它各自出现的概率再加总，得到的才是按出现频率加权的中心位置（物理上对应在一根轻杆的刻度 $$1, 2, 5$$ 处分别挂上质量为 $$0.5, 0.3, 0.2$$ 的砝码时的重心支点）。

概率论把这个按概率加权的平均值称为随机变量 $$X$$ 的数学期望（Expectation，简称期望或均值 Mean），记作 $$\mathbb{E}[X]$$（常简记为字母 $$\mu$$）。离散型变量对质量函数 $$p(x)$$ 求和，连续型变量对密度函数 $$f(x)$$ 积分（要求级数或积分绝对收敛）：

$$
\mathbb{E}[X] = \sum_{x \in \mathcal{X}} x\,p(x), \qquad \mathbb{E}[X] = \int_{-\infty}^{+\infty} x\,f(x)\,\mathrm{d}x
$$
{: #eq-exp-def }

有时需要求随机变量经过某个函数变换后的期望 $$\mathbb{E}[g(X)]$$（例如某项二次惩罚成本 $$g(X) = X^2$$）。计算时不需要先重推出新变量 $$Y = g(X)$$ 的概率分布，直接在原分布下把每个取值 $$x$$ 替换成函数值 $$g(x)$$，仍乘原来的概率 $$p(x)$$（或密度 $$f(x)$$）求和即可：

$$
\mathbb{E}[g(X)] = \sum_{x \in \mathcal{X}} g(x)\,p(x), \qquad \mathbb{E}[g(X)] = \int_{-\infty}^{+\infty} g(x)\,f(x)\,\mathrm{d}x
$$
{: #eq-lotus }

例如上面请求耗时 $$X$$ 的平方期望为 $$\mathbb{E}[X^2] = 1^2 \times 0.5 + 2^2 \times 0.3 + 5^2 \times 0.2 = 0.5 + 1.2 + 5.0 = 6.7$$。对比刚才算出的 $$(\mathbb{E}[X])^2 = 2.1^2 = 4.41$$ 可以看到，非线性变换不能直接交换到期望符号外面（$$\mathbb{E}[X^2] \ne (\mathbb{E}[X])^2$$），两者相差的 $$6.7 - 4.41 = 2.29$$ 下一节正好用来刻画波动大小。

先把上一篇三种基础分布的期望算出来：

1. 伯努利分布 $$X \sim \mathrm{Bernoulli}(p)$$：只取 $$0$$ 和 $$1$$，代入[式](#eq-exp-def)得 $$\mathbb{E}[X] = 0 \cdot (1 - p) + 1 \cdot p = p$$。
2. 连续均匀分布 $$X \sim \mathcal{U}(a, b)$$：区间 $$[a, b]$$ 上密度为常数 $$1 / (b - a)$$，积分得 $$\mathbb{E}[X] = \int_a^b \dfrac{x}{b - a}\,\mathrm{d}x = \dfrac{b^2 - a^2}{2(b - a)} = \dfrac{(b - a)(b + a)}{2(b - a)} = \dfrac{a + b}{2}$$，恰好落在区间正中点。
3. 标准正态分布 $$Z \sim \mathcal{N}(0, 1)$$：被积函数 $$\dfrac{1}{\sqrt{2\pi}}\,z\,e^{-z^2 / 2}$$ 在正负半轴上大小相等、正负号相反（奇函数），正负积分面积完全抵消，故 $$\mathbb{E}[Z] = 0$$。

非线性函数不能随便穿过期望号，但线性组合（乘常数、加常数以及两个随机变量相加）却可以自由穿进穿出。先看单变量的线性变换 $$aX + b$$（其中 $$a, b \in \mathbb{R}$$ 为常数）：按[式](#eq-lotus)展开 $$\sum_x (ax + b)p(x) = a\sum_x x\,p(x) + b\sum_x p(x)$$，利用归一性 $$\sum_x p(x) = 1$$ 立得 $$\mathbb{E}[aX + b] = a\mathbb{E}[X] + b$$。由此也能顺带算出一般高斯分布 $$X = \mu + \sigma Z \sim \mathcal{N}(\mu, \sigma^2)$$ 的期望：$$\mathbb{E}[X] = \mu + \sigma\mathbb{E}[Z] = \mu + 0 = \mu$$，证实位置参数 $$\mu$$ 正是高斯分布的均值。

再看两个随机变量相加的期望 $$\mathbb{E}[X + Y]$$。例如一条请求的总耗时由预填充耗时 $$X$$ 与解码耗时 $$Y$$ 相加而成，两段耗时受同一条输入长度影响，并不相互独立；此时总耗时的期望还能不能直接拆成两段期望之和？回到第六篇的联合概率 $$p(x, y) = P(X = x, Y = y)$$ 与[边缘化求和公式](/notes/math-06-probability-basics/#eq-marginal) $$\sum_y p(x, y) = p_X(x)$$、$$\sum_x p(x, y) = p_Y(y)$$，按定义把双重求和拆成两项：

$$
\begin{aligned}
\mathbb{E}[X + Y] &= \sum_{x} \sum_{y} (x + y)\,p(x, y) \\
&= \sum_{x} x \!\left(\sum_{y} p(x, y)\right) + \sum_{y} y \!\left(\sum_{x} p(x, y)\right) \\
&= \sum_{x} x\,p_X(x) + \sum_{y} y\,p_Y(y) = \mathbb{E}[X] + \mathbb{E}[Y]
\end{aligned}
$$
{: #eq-exp-linear }

推导全程只用了乘法分配律和边缘概率定义，没有对 $$p(x, y)$$ 做任何独立性假设。因此通过有限步递推，<span id="ref-exp-linear-any">无论 $$X_1, \dots, X_n$$ 之间存在多么复杂的强相关关系，期望的线性性质永远严格成立</span>：

$$
\mathbb{E}\!\left[\sum_{i=1}^{n} a_i X_i + b\right] = \sum_{i=1}^{n} a_i\,\mathbb{E}[X_i] + b
$$
{: #eq-exp-linear-sum }

利用[式](#eq-exp-linear-sum)求上一篇[二项分布](/notes/math-07-common-distributions/#eq-binomial) $$S_n \sim \mathrm{Binomial}(n, p)$$ 的期望就无需化简组合数阶乘：把 $$n$$ 次试验通过的总数拆成 $$n$$ 个伯努利变量之和 $$S_n = X_1 + X_2 + \cdots + X_n$$（每次都有 $$\mathbb{E}[X_i] = p$$），直接相加得 $$\mathbb{E}[S_n] = \sum_{i=1}^n \mathbb{E}[X_i] = np$$。例如抽样 $$8$$ 次、单次通过率 $$0.6$$ 时，平均通过份数为 $$8 \times 0.6 = 4.8$$。

## 方差、标准差与协方差

只看期望 $$\mu = \mathbb{E}[X]$$ 无法反映数据的稳定性。假设甲、乙两台节点的平均响应耗时都是 $$\mu = 2.1$$ 秒：甲节点每次都紧贴在 $$2.0 \sim 2.2$$ 秒之间（取 $$2.0, 2.1, 2.2$$ 秒的概率分别为 $$0.45, 0.10, 0.45$$）；乙节点则是第一节那种分布（$$1$$ 秒占 $$0.5$$、$$2$$ 秒占 $$0.3$$、$$5$$ 秒占 $$0.2$$），平时很快，但有 $$20\%$$ 的请求会卡到 $$5$$ 秒。要区分这两种分布，必须度量随机变量偏离自身均值 $$\mu$$ 的平均幅度。

如果直接对偏离量 $$X - \mu$$ 取期望，按线性性质[式](#eq-exp-linear-sum)会得到 $$\mathbb{E}[X - \mu] = \mathbb{E}[X] - \mu = 0$$，高于均值与低于均值的偏差永远正负相抵。为了消除正负号且保持函数处处光滑可导，标准做法是先把偏离量平方再取期望，称为随机变量 $$X$$ 的方差（Variance），记作 $$\mathrm{Var}(X)$$；由于平方会把原来的物理单位（如“秒”）变成平方单位（“秒$$^2$$”），再对方差开非负平方根就把量纲还原回与均值相同的尺度，称为标准差（Standard Deviation），记作 $$\sigma_X$$（或简记为 $$\sigma$$）：

$$
\mathrm{Var}(X) = \mathbb{E}\bigl[(X - \mu)^2\bigr], \qquad \sigma_X = \sqrt{\mathrm{Var}(X)}
$$
{: #eq-var-def }

手算方差时很少每次先减均值再平方，展开平方项 $$(X - \mu)^2 = X^2 - 2\mu X + \mu^2$$ 并注意到 $$\mu = \mathbb{E}[X]$$ 是固定常数，逐项套用期望线性性质：

$$
\begin{aligned}
\mathrm{Var}(X) &= \mathbb{E}\bigl[X^2 - 2\mu X + \mu^2\bigr] \\
&= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2 \\
&= \mathbb{E}[X^2] - 2\mu^2 + \mu^2 = \mathbb{E}[X^2] - \bigl(\mathbb{E}[X]\bigr)^2
\end{aligned}
$$
{: #eq-var-shortcut }

即“平方的期望减去期望的平方”。把乙节点的 $$\mathbb{E}[X] = 2.1$$ 与第一节算好的 $$\mathbb{E}[X^2] = 6.7$$ 代入[式](#eq-var-shortcut)，一步算出乙节点方差为 $$6.7 - 2.1^2 = 2.29\text{ 秒}^2$$，标准差为 $$\sqrt{2.29} \approx 1.513$$ 秒；而甲节点的方差只有 $$0.45 \times (-0.1)^2 + 0 + 0.45 \times 0.1^2 = 0.009\text{ 秒}^2$$，标准差约 $$0.095$$ 秒（见下图 1 左侧对比）。同理算伯努利分布 $$X \sim \mathrm{Bernoulli}(p)$$ 的方差：由于 $$0^2 = 0,\; 1^2 = 1$$，恒有 $$X^2 = X$$，故 $$\mathbb{E}[X^2] = p$$，代入[式](#eq-var-shortcut)得 $$\mathrm{Var}(X) = p - p^2 = p(1 - p)$$（当 $$p = 0.5$$ 正反各半时方差达到最大值 $$0.25$$；当 $$p = 0$$ 或 $$1$$ 结果毫无悬念时方差降为 $$0$$）。

对随机变量做线性缩放和平移 $$aX + b$$ 时，新的均值为 $$a\mu + b$$，相减时平移常数 $$b$$ 直接抵消：$$(aX + b) - (a\mu + b) = a(X - \mu)$$。平方后把常数因子 $$a^2$$ 提出期望号外，得到方差的缩放公式：

$$
\mathrm{Var}(aX + b) = \mathbb{E}\bigl[a^2 (X - \mu)^2\bigr] = a^2\,\mathrm{Var}(X)
$$
{: #eq-var-scale }

直观上，把整个分布左右整体平移 $$b$$ 并不会改变它的胖瘦离散程度，因此常数加减不影响方差；而横向拉伸 $$a$$ 倍会让方差放大 $$a^2$$ 倍（标准差放大 $$\lvert a \rvert$$ 倍）。这也顺带证实了上一篇高斯分布 $$X = \mu + \sigma Z$$（其中标准正态 $$\mathrm{Var}(Z) = 1$$）的方差恰为 $$\mathrm{Var}(X) = \sigma^2 \mathrm{Var}(Z) = \sigma^2$$。

现在问与期望线性性质平行的问题：两个随机变量之和 $$X + Y$$ 的方差 $$\mathrm{Var}(X + Y)$$，是否也永远等于 $$\mathrm{Var}(X) + \mathrm{Var}(Y)$$？记 $$\mu_X = \mathbb{E}[X]$$、$$\mu_Y = \mathbb{E}[Y]$$，把和的偏差拆成两组 $$(X + Y) - (\mu_X + \mu_Y) = (X - \mu_X) + (Y - \mu_Y)$$ 代入方差定义展开完全平方：

$$
\begin{aligned}
\mathrm{Var}(X + Y) &= \mathbb{E}\Bigl[\bigl((X - \mu_X) + (Y - \mu_Y)\bigr)^2\Bigr] \\
&= \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr]
\end{aligned}
$$
{: #eq-var-two }

与期望不同，右边多出了一项两倍的交叉偏离乘积期望。观察 $$\mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr]$$ 的正负号含义：如果每当 $$X$$ 高于自身均值（$$X - \mu_X > 0$$）时，$$Y$$ 也大概率高于自身均值（$$Y - \mu_Y > 0$$），或者两者同时低于均值，乘积便总为正，两股同向波动叠加在一起会让 $$X + Y$$ 的总方差比各自方差之和更大；反过来，如果 $$X$$ 偏高时 $$Y$$ 往往偏低（一涨一跌互相填补），乘积为负，总方差就会减小。

这个衡量两个变量线性协同波动方向与幅度的期望定义为 $$X$$ 与 $$Y$$ 的协方差（Covariance），记作 $$\mathrm{Cov}(X, Y)$$；展开 $$(X - \mu_X)(Y - \mu_Y) = XY - \mu_X Y - \mu_Y X + \mu_X\mu_Y$$ 取期望即可得到它的简便算法 $$\mathbb{E}[XY] - \mu_X\mu_Y$$。进一步除以各自标准差消除量纲，就得到取值落在 $$[-1, 1]$$ 之间的相关系数（Correlation Coefficient）$$\rho_{XY}$$（几何上对应第二篇去均值后的[余弦相似度](/notes/math-02-dot-norm-projection/#eq-cos-sim)）：

$$
\begin{aligned}
\mathrm{Cov}(X, Y) &= \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y], \\
\rho_{XY} &= \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}
\end{aligned}
$$
{: #eq-cov-def }

当 $$X$$ 与 $$Y$$ 相互独立时，按第六篇的[独立乘积定义](/notes/math-06-probability-basics/#eq-indep) $$p(x, y) = p_X(x)p_Y(y)$$，乘积的期望可以因式分解为 $$\mathbb{E}[XY] = \sum_x \sum_y xy\,p_X(x)p_Y(y) = \bigl(\sum_x x\,p_X(x)\bigr)\bigl(\sum_y y\,p_Y(y)\bigr) = \mathbb{E}[X]\,\mathbb{E}[Y]$$，代入[式](#eq-cov-def)立得 $$\mathrm{Cov}(X, Y) = 0$$。推广到 $$n$$ 个随机变量，只要它们两两不相关（即 $$i \ne j$$ 时 $$\mathrm{Cov}(X_i, X_j) = 0$$；两两独立是其中最常见的充分条件），所有交叉项全部消失，和的方差才等于各自方差之和：

$$
\mathrm{Var}\!\left(\sum_{i=1}^{n} X_i\right) = \sum_{i=1}^{n} \mathrm{Var}(X_i) \qquad (\text{当 } i \ne j \text{ 时 } \mathrm{Cov}(X_i, X_j) = 0)
$$
{: #eq-var-sum }

[式](#eq-var-sum)把前几篇留下的三处尺度结论一次全部补齐：第一，二项分布 $$S_n = \sum_{i=1}^n X_i$$ 由 $$n$$ 次独立伯努利试验相加而成，方差直接等于 $$n$$ 倍单次方差 $$\mathrm{Var}(S_n) = np(1 - p)$$；第二，第二篇[缩放点积注意力除以 $$\sqrt{d}$$](/notes/math-02-dot-norm-projection/#eq-attn) 中，$$d$$ 个独立、零均值、方差为 $$1$$ 的分量乘积相加，点积方差累加为 $$d$$、标准差为 $$\sqrt{d}$$；第三，第七篇[权重高斯初始化](/notes/math-07-common-distributions/#eq-init-scale)中 $$d_{\text{in}}$$ 个方差为 $$\sigma^2$$ 的独立项相加，输出方差为 $$d_{\text{in}}\sigma^2$$，因此必须取 $$\sigma = 1 / \sqrt{d_{\text{in}}}$$ 才能令输出方差保持为 $$1$$。

最后需要区分“不相关（$$\mathrm{Cov} = 0$$）”与“独立”：独立一定能推出 $$\mathrm{Cov}(X, Y) = 0$$，但反过来 $$\mathrm{Cov}(X, Y) = 0$$ 推不出独立。例如设 $$X$$ 等概率地取 $$-1, 0, 1$$（概率各为 $$1/3$$，均值 $$\mathbb{E}[X] = 0$$），令 $$Y = X^2$$。知道了 $$X$$ 就百分之百确定了 $$Y$$，两者完全不独立；但由于 $$XY = X^3 = X$$，算得 $$\mathbb{E}[XY] = \mathbb{E}[X] = 0 = \mathbb{E}[X]\,\mathbb{E}[Y]$$，协方差却严格等于 $$0$$。原因如本节下方图 1 右侧第三格所示：协方差只检测单调倾斜的线性趋势，左右对称的抛物线依赖在正负半轴上正好互相抵消。

{% include figure.html src="/assets/images/math-08-expectation-variance-estimation/01-expectation-variance-cov.svg" alt="左侧对比同一均值支点 2.1 秒下甲节点低方差与乙节点高方差分布，右侧并列展示正协方差、负协方差以及 Y 等于 X 平方的零协方差非独立散点" caption="图 1：同均值（μ = 2.1 秒）下的低方差与高方差分布对比（左），以及协方差的三种典型关系（右）" %}

## 样本均值、大数定律与无偏估计

前两节计算 $$\mu = \mathbb{E}[X]$$ 和 $$\sigma^2 = \mathrm{Var}(X)$$ 时，都假定真实的概率分布已经完全已知。现实任务里真实分布往往未知：例如想测量一个大模型在数学题集上的真实准确率或平均耗时 $$\mu$$，只能从总体分布里独立同分布（i.i.d.）地抽取 $$n$$ 个样本 $$X_1, X_2, \dots, X_n$$（每项均满足 $$\mathbb{E}[X_i] = \mu$$、$$\mathrm{Var}(X_i) = \sigma^2$$），用样本算出的某个函数 $$\hat{\theta}(X_1, \dots, X_n)$$ 去估计未知总体参数 $$\theta$$（统计学习惯在参数上方加尖帽 $$\hat{\cdot}$$ 表示由样本算出的估计量 Estimator）。

估计总体均值 $$\mu$$ 最自然的统计量是样本均值（Sample Mean）$$\bar{X}_n = \dfrac{1}{n}\sum_{i=1}^n X_i$$。由于每次重抽一批样本都会算出略微不同的 $$\bar{X}_n$$，估计量 $$\bar{X}_n$$ 本身也是一个随机变量，我们可以直接算出它自己的期望和方差：

1. 先求 $$\bar{X}_n$$ 的期望。套用期望线性性质[式](#eq-exp-linear-sum)把常数 $$1/n$$ 和求和号提出来：

   $$
   \mathbb{E}[\bar{X}_n] = \frac{1}{n}\sum_{i=1}^{n} \mathbb{E}[X_i] = \frac{n\mu}{n} = \mu
   $$
   {: #eq-sample-mean-exp }

   若一个估计量 $$\hat{\theta}$$ 的期望严格等于被估参数的真值 $$\theta$$（即系统偏差 $$\mathrm{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta = 0$$），则称 $$\hat{\theta}$$ 是 $$\theta$$ 的无偏估计（Unbiased Estimator）。[式](#eq-sample-mean-exp)表明样本均值不会系统性高估或低估真值，是总体均值 $$\mu$$ 的无偏估计。

2. 再求 $$\bar{X}_n$$ 的方差，看单次抽样算出的 $$\bar{X}_n$$ 围绕真值 $$\mu$$ 抖动有多大。先用方差缩放公式[式](#eq-var-scale)把系数 $$1/n$$ 提出变成 $$1/n^2$$，再用独立变量和的方差公式[式](#eq-var-sum)：

   $$
   \mathrm{Var}(\bar{X}_n) = \mathrm{Var}\!\left(\frac{1}{n}\sum_{i=1}^{n} X_i\right) = \frac{1}{n^2}\sum_{i=1}^{n} \mathrm{Var}(X_i) = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n}
   $$
   {: #eq-sample-mean-var }

对方差开方，得到样本均值的标准差为 $$\sigma / \sqrt{n}$$（统计上专称为标准误，Standard Error）。由[式](#eq-sample-mean-var)可以看到，随着样本量 $$n \to \infty$$，$$\bar{X}_n$$ 的期望保持在 $$\mu$$ 不变，而方差 $$\sigma^2 / n \to 0$$，样本均值以趋近于 $$1$$ 的概率收敛到真实总体期望 $$\mu$$，这就是大数定律（Law of Large Numbers）的核心结论（中心极限定理进一步证明，无论单样本原始分布形态如何，只要方差有限，$$n$$ 足够大时 $$\bar{X}_n$$ 的分布都会逼近高斯分布 $$\mathcal{N}(\mu, \sigma^2 / n)$$）。

同时要注意标准误 $$\sigma / \sqrt{n}$$ 里的根号衰减率：样本量 $$n$$ 扩大 $$4$$ 倍，估计误差宽度才减半；想把误差缩小到 $$1 / 10$$，评测样本量必须扩大 $$100$$ 倍。以评测集准确率为例，设模型真实单题通过率为 $$p = 0.6$$，单题伯努利标准差为 $$\sigma = \sqrt{0.6 \times 0.4} \approx 0.49$$：若只测 $$n = 100$$ 道题，标准误高达 $$0.49 / \sqrt{100} = 4.9\%$$，两次评测相差两三个百分点完全可能只是抽样噪声；把题集扩充到 $$n = 2500$$ 道，标准误才压低到 $$0.49 / 50 \approx 0.98\%$$。

接着估计未知的总体方差 $$\sigma^2$$。假如真实均值 $$\mu$$ 已知，直接算 $$\frac{1}{n}\sum_{i=1}^n (X_i - \mu)^2$$ 期望就是 $$\sigma^2$$。但现实中 $$\mu$$ 同样未知，只能拿同一批样本刚算出的样本均值 $$\bar{X}_n$$ 代进去算经验方差 $$S_{\text{emp}}^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X}_n)^2$$。为什么统计学教材里的无偏样本方差分母写的却是 $$n - 1$$ 而不是 $$n$$？

先看直观原因：$$\bar{X}_n$$ 是由当前这 $$n$$ 个样本自己算出来的重心，总是自动往当前这批样本扎堆的一侧偏移（最极端的情形是只抽 $$n = 1$$ 个样本 $$X_1$$，此时 $$\bar{X}_1 = X_1$$，离差 $$X_1 - \bar{X}_1 = 0$$，除以 $$n$$ 算出的经验方差恒为 $$0$$，严重低估真实方差 $$\sigma^2$$）。为了精确算出它到底少算了多少，在 $$X_i - \bar{X}_n$$ 中间一减一加插入真实均值 $$\mu$$，拆成 $$(X_i - \mu) - (\bar{X}_n - \mu)$$ 后分三步展开平方和：

1. 对每一项展开完全平方并求和：

   $$
   \sum_{i=1}^{n} (X_i - \bar{X}_n)^2 = \sum_{i=1}^{n} (X_i - \mu)^2 - 2(\bar{X}_n - \mu)\sum_{i=1}^{n} (X_i - \mu) + \sum_{i=1}^{n} (\bar{X}_n - \mu)^2
   $$

2. 化简后两项：根据 $$\bar{X}_n$$ 的定义，$$\sum_{i=1}^n (X_i - \mu) = n\bar{X}_n - n\mu = n(\bar{X}_n - \mu)$$，因此中间项变成 $$-2n(\bar{X}_n - \mu)^2$$；最后一项是 $$n$$ 个与下标 $$i$$ 无关的相同项相加，等于 $$+n(\bar{X}_n - \mu)^2$$。两项合并只剩 $$-n(\bar{X}_n - \mu)^2$$：

   $$
   \sum_{i=1}^{n} (X_i - \bar{X}_n)^2 = \sum_{i=1}^{n} (X_i - \mu)^2 - n(\bar{X}_n - \mu)^2
   $$

3. 对等式两边同时取期望：右边第一项里每个 $$\mathbb{E}[(X_i - \mu)^2] = \sigma^2$$，$$n$$ 项之和为 $$n\sigma^2$$；右边第二项里的 $$\mathbb{E}[(\bar{X}_n - \mu)^2]$$ 正是刚才[式](#eq-sample-mean-var)求出的样本均值方差 $$\mathrm{Var}(\bar{X}_n) = \sigma^2 / n$$。代入相消得

   $$
   \mathbb{E}\!\left[\sum_{i=1}^{n} (X_i - \bar{X}_n)^2\right] = n\sigma^2 - n \cdot \frac{\sigma^2}{n} = (n - 1)\sigma^2
   $$

推导清楚地揭示了少掉的那一份 $$\sigma^2$$ 去哪了：由于 $$n$$ 个离差恒满足等式约束 $$\sum_{i=1}^n (X_i - \bar{X}_n) = 0$$，前 $$n - 1$$ 项一旦确定，最后一项便随之唯一确定。统计上把可独立变动的数值个数称为自由度（Degrees of Freedom），拿同一批样本先估计一次均值 $$\bar{X}_n$$ 消耗了 $$1$$ 个自由度，使平方和的期望从 $$n\sigma^2$$ 缩减成了 $$(n - 1)\sigma^2$$。如果除以 $$n$$，期望是 $$\frac{n - 1}{n}\sigma^2 < \sigma^2$$（系统偏低 $$-\sigma^2 / n$$）；只有把分母改成 $$n - 1$$（要求 $$n \ge 2$$，这一步称为贝塞尔校正 Bessel's Correction），才能得到总体方差的无偏估计 $$S^2$$：

$$
S^2 = \frac{1}{n - 1}\sum_{i=1}^{n} (X_i - \bar{X}_n)^2, \qquad \mathbb{E}[S^2] = \sigma^2
$$
{: #eq-unbiased-var }

综合评价任意一个估计量 $$\hat{\theta}$$ 与真值 $$\theta$$ 的总体接近程度时，最常用的指标是均方误差（Mean Squared Error，简称 MSE）$$\mathrm{MSE}(\hat{\theta}) = \mathbb{E}\bigl[(\hat{\theta} - \theta)^2\bigr]$$。用同样的一减一加技巧插入估计量自身的均值 $$\bar{\theta} = \mathbb{E}[\hat{\theta}]$$，展开 $$\bigl[(\hat{\theta} - \bar{\theta}) + (\bar{\theta} - \theta)\bigr]^2$$，由于 $$\bar{\theta} - \theta$$ 是常数且 $$\mathbb{E}[\hat{\theta} - \bar{\theta}] = 0$$，交叉项消失，均方误差恰好拆成估计量的方差与偏差平方之和：

$$
\mathrm{MSE}(\hat{\theta}) = \mathbb{E}\bigl[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2\bigr] + \bigl(\mathbb{E}[\hat{\theta}] - \theta\bigr)^2 = \mathrm{Var}(\hat{\theta}) + \bigl(\mathrm{Bias}(\hat{\theta})\bigr)^2
$$
{: #eq-mse-bv }

[式](#eq-mse-bv)说明“无偏”并不是唯一追求的目标：当某个无偏估计的方差极大（单次采样忽高忽低）时，适当容忍一点微小的偏差来大幅压低方差，往往能让总均方误差显著下降。

{% include figure.html src="/assets/images/math-08-expectation-variance-estimation/02-lln-bias-variance.svg" alt="左侧展示样本均值分布在 n=1、4、16 时围绕真实均值 μ 逐级收窄，右侧对比除以 n 的经验方差期望偏低而除以 n-1 的样本方差期望对准真实方差 σ²" caption="图 2：样本均值分布随样本量 n 按 σ / √n 收缩（左），以及方差估计中除以 n 与除以 n−1 的期望位置对比（右）" %}

## 在大模型里

### LayerNorm 与 RMSNorm 的特征维统计归一化

第七篇看到，多层线性矩阵相乘会让隐藏向量的方差随层数指数放大或缩小。除了初始化时取 $$1 / \sqrt{d_{\text{in}}}$$ 之外，Transformer 在每个注意力子层和前馈子层入口都加了一道归一化层，直接把当前词元的 $$d$$ 维隐藏向量 $$\mathbf{x} = [x_1, x_2, \dots, x_d]^\top \in \mathbb{R}^d$$ 当作 $$d$$ 个样本点，现算经验统计量将数值拉回标准尺度。

原始 Transformer 采用的层归一化（Layer Normalization，简称 LayerNorm）先沿特征维 $$d$$ 算出均值 $$\hat{\mu}$$ 与经验方差 $$\hat{\sigma}^2$$（此处目的只是把当前向量各分量的经验方差缩放到 $$1$$，并非抽样推断外部总体，且 $$d = 4096$$ 时 $$d$$ 与 $$d - 1$$ 相差不足万分之三，因此直接除以 $$d$$），标准化后再乘可学习的逐通道缩放参数 $$\gamma_i$$ 并加偏移 $$\beta_i$$（分母加极小正数 $$\epsilon \approx 10^{-5}$$ 防止全零向量除零）：

$$
\begin{aligned}
\hat{\mu} &= \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \hat{\sigma}^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \hat{\mu})^2, \\
y_i &= \gamma_i\,\frac{x_i - \hat{\mu}}{\sqrt{\hat{\sigma}^2 + \epsilon}} + \beta_i
\end{aligned}
$$
{: #eq-layernorm }

套用前面的平移与方差缩放性质[式](#eq-var-scale)就能核对它的效果：减去自身均值 $$\hat{\mu}$$ 后新均值为 $$0$$；再除以标准差 $$\hat{\sigma}$$（忽略 $$\epsilon$$）后，新方差变成 $$\hat{\sigma}^2 / \hat{\sigma}^2 = 1$$。后续实验表明，LayerNorm 稳定深层训练的核心收益来自“除以波动尺度”，强制把均值平移到 $$0$$ 作用不大却多花一次全向量归约求和；因此 LLaMA、Qwen 等模型普遍改用第二篇介绍的[均方根归一化 RMSNorm](/notes/math-02-dot-norm-projection/#eq-rmsnorm)，省掉减 $$\hat{\mu}$$ 和加 $$\beta_i$$，直接除以均方根 $$\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}$$ 控制向量幅度。

### 小批次随机梯度的无偏性与批次大小缩放

大模型预训练语料动辄包含数万亿词元（总样本条数 $$N$$ 极大），全局训练损失定义为全体样本损失的平均值 $$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^N \ell(D_i; \theta) = \mathbb{E}_D[\ell(D; \theta)]$$。按求导的加法线性法则，真实全局梯度等于单样本梯度的总体期望 $$\mathbf{g} = \nabla_\theta \mathcal{L}(\theta) = \mathbb{E}_D[\nabla_\theta \ell(D; \theta)]$$。

如果每更新一步权重都要把几万亿词元全部算完一遍，训练一步就要耗费数周。实际优化器（如随机梯度下降 SGD 与 AdamW）每一步只从语料库里随机抽取一个小批次（Mini-batch）共 $$B$$ 条样本 $$D_{i_1}, \dots, D_{i_B}$$，用这 $$B$$ 条样本梯度的样本均值代替全局梯度：

$$
\hat{\mathbf{g}}_B = \frac{1}{B}\sum_{b=1}^{B} \nabla_\theta \ell(D_{i_b}; \theta)
$$
{: #eq-minibatch-grad }

直接套用第三节样本均值的两条公式[式](#eq-sample-mean-exp)与[式](#eq-sample-mean-var)，小批次训练之所以可行就有了严格解释：

1. 方向无偏：$$\mathbb{E}[\hat{\mathbf{g}}_B] = \mathbf{g}$$。即便批次大小 $$B$$ 远小于总语料规模 $$N$$，单步算出的随机梯度虽然带有抽样噪声，但它的期望严格对准真实的全局梯度方向，长期迭代不会系统性跑偏。
2. 噪声方差随 $$1 / B$$ 下降：设单样本梯度在某坐标上的方差为 $$\sigma_g^2$$，则小批次梯度的方差为 $$\sigma_g^2 / B$$，标准误为 $$\sigma_g / \sqrt{B}$$。把全局批次大小 $$B$$ 扩大 $$4$$ 倍，梯度方向的随机抖动幅度（标准误）就减半，参数更新轨迹更平滑，因而允许配合更大的学习率迈步（第 11 篇讲梯度下降时会继续讨论批次大小与学习率的缩放关系）。

### 蒙特卡洛估计与强化学习后训练中的均值基线减方差

在大模型强化学习后训练（如 RLHF、GRPO）中，给定提示词 $$c$$，策略模型 $$p_\theta(y \mid c)$$ 生成完整回复序列 $$y$$ 并拿到标量奖励 $$R(y)$$（例如代码题通过单元测试得 $$1$$ 分、未通过得 $$0$$ 分），训练目标是最大化期望奖励 $$J(\theta) = \mathbb{E}_{y \sim p_\theta(\cdot \mid c)}[R(y)] = \sum_y R(y)\,p_\theta(y \mid c)$$。

第六篇算过，所有可能回复序列 $$y$$ 的组合总数高达 $$V^T$$ 量级，[式](#eq-exp-def)里的精确求和根本无法遍历。工程上的解法就是用样本均值近似理论期望：从当前模型分布 $$p_\theta(\cdot \mid c)$$ 中独立采样 $$G$$ 条完整回复 $$y^{(1)}, \dots, y^{(G)}$$（例如 GRPO 对每道题采样 $$G = 8$$ 或 $$16$$ 条回复），用 $$\hat{J} = \frac{1}{G}\sum_{k=1}^G R(y^{(k)})$$ 估计期望奖励。这种通过随机采样求样本平均来近似复杂期望或高维积分的通用方法，称为蒙特卡洛估计（Monte Carlo Estimation）。

由于每道题只采样十来条回复，直接用单条原始奖励加权对数概率梯度 $$\hat{\mathbf{g}} = R(y)\,\nabla_\theta \log p_\theta(y \mid c)$$ 更新参数时，梯度方差会非常大。怎样在不引入任何偏差的前提下把梯度方差降下来？先证一个关键恒等式：利用第四篇复合对数求导关系 $$\nabla_\theta \log p_\theta = (\nabla_\theta p_\theta) / p_\theta$$，以及合法概率分布对所有可能序列求和恒等于常数 $$1$$（$$\sum_y p_\theta(y \mid c) = 1$$），求对数概率梯度自身的期望：

$$
\begin{aligned}
\mathbb{E}_{y \sim p_\theta}\bigl[\nabla_\theta \log p_\theta(y \mid c)\bigr] &= \sum_{y} p_\theta(y \mid c)\,\frac{\nabla_\theta p_\theta(y \mid c)}{p_\theta(y \mid c)} \\
&= \nabla_\theta \!\left(\sum_{y} p_\theta(y \mid c)\right) = \nabla_\theta (1) = \mathbf{0}
\end{aligned}
$$
{: #eq-score-zero }

对数概率梯度的期望恒为零向量。利用这一性质，从奖励 $$R(y)$$ 中减去任意一个不依赖当前单条采样结果 $$y$$ 的基线常数 $$b$$（Baseline，常取这道题的平均奖励基线），构造新梯度估计量 $$\tilde{\mathbf{g}} = \bigl(R(y) - b\bigr)\,\nabla_\theta \log p_\theta(y \mid c)$$，按期望线性性质拆开可得

$$
\mathbb{E}[\tilde{\mathbf{g}}] = \mathbb{E}\bigl[R(y)\,\nabla_\theta \log p_\theta(y \mid c)\bigr] - b\,\mathbb{E}\bigl[\nabla_\theta \log p_\theta(y \mid c)\bigr] = \mathbb{E}[\hat{\mathbf{g}}] - b \cdot \mathbf{0} = \mathbb{E}[\hat{\mathbf{g}}]
$$

减去基线 $$b$$ 完全不改变梯度期望（依然无偏），却能大幅压低方差：例如某批回复的原始得分都在 $$99 \sim 101$$ 之间，直接乘 $$R(y)$$ 会把随机梯度噪声放大约 $$100$$ 倍（方差放大 $$10000$$ 倍），而且无论得 $$99$$ 分还是 $$101$$ 分都在正向推高概率；减去均值基线 $$b = 100$$ 后，乘数变成 $$-1 \sim +1$$，不仅方差由[式](#eq-var-scale)骤降四个数量级，还自然实现了“高于平均水平的回复调高概率、低于平均水平的回复压低概率”。GRPO 算法对同一提示词采出 $$G$$ 条回复后，计算组内样本均值 $$\bar{R}$$ 与样本标准差 $$S_R$$ 将奖励标准化为 $$(R_k - \bar{R}) / S_R$$，运用的正是这一套减均值基线降方差与除标准差稳尺度的统计原理（第 16 篇后训练数学会完整推演该算法）。

下表汇总了本篇推导的数字特征、统计估计公式及其在大模型中的对应应用：

| 概念与统计量 | 核心公式 | 成立条件或关键性质 | 大模型中的典型对应 |
| --- | --- | --- | --- |
| 数学期望（均值） | $$\mathbb{E}[X] = \sum_x x\,p(x)$$ 或 $$\int x\,f(x)\,\mathrm{d}x$$ | 按概率加权的分布重心 | 期望损失、自回归生成的期望奖励 |
| 期望的线性性质 | $$\mathbb{E}\bigl[\sum_i a_i X_i + b\bigr] = \sum_i a_i \mathbb{E}[X_i] + b$$ | 恒成立，无需变量相互独立 | 复合损失拆项求导、基线不改变梯度期望 |
| 方差与缩放法则 | $$\mathrm{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$，$$\mathrm{Var}(aX+b) = a^2\mathrm{Var}(X)$$ | 平移不改方差，缩放平方放大 | LayerNorm / RMSNorm 尺度控制、减基线降方差 |
| 协方差与独立和方差 | $$\mathrm{Cov}(X, Y) = \mathbb{E}[XY] - \mu_X\mu_Y$$；不相关时 $$\mathrm{Var}(\sum X_i) = \sum \mathrm{Var}(X_i)$$ | 独立必不相关，不相关未必独立 | 注意力除以 $$\sqrt{d}$$、权重 $$1/\sqrt{d_{\text{in}}}$$ 初始化证明 |
| 样本均值与标准误 | $$\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$$，$$\mathbb{E}[\bar{X}_n] = \mu$$，$$\mathrm{Var}(\bar{X}_n) = \sigma^2 / n$$ | i.i.d. 抽样下无偏，标准误按 $$1/\sqrt{n}$$ 收敛 | 小批次随机梯度无偏性、评测集规模与误差范围 |
| 无偏样本方差与 MSE | $$S^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X}_n)^2$$；$$\mathrm{MSE}(\hat{\theta}) = \mathrm{Var}(\hat{\theta}) + \mathrm{Bias}^2$$ | 估计均值占 $$1$$ 自由度，除以 $$n-1$$ 消除负偏 | 组内奖励标准化、强化学习优势估计的偏差方差权衡 |

## 参考资料

- Joseph K. Blitzstein、Jessica Hwang，[Introduction to Probability](https://projects.iq.harvard.edu/stat110/home)（第 2 版），CRC Press，2019，第 4 章 Expectation、第 7 章 Joint Distributions（协方差与相关性）、第 10 章 Inequalities and Limit Theorems（大数定律与中心极限定理）。
- Marc Peter Deisenroth、A. Aldo Faisal、Cheng Soon Ong，[Mathematics for Machine Learning](https://mml-book.github.io/)，Cambridge University Press，2020，第 6.4 节 Summary Statistics and Independence（均值、方差、协方差及矩阵运算性质）。
- Ian Goodfellow、Yoshua Bengio、Aaron Courville，[Deep Learning](https://www.deeplearningbook.org/)，MIT Press，2016，第 3.8 节 Expectation, Variance and Covariance、第 5.4 节 Estimators, Bias and Variance（点估计、贝塞尔校正与均方误差的偏差方差分解）、第 8.1.3 节 Batch and Minibatch Algorithms。
- Jimmy Lei Ba、Jamie Ryan Kiros、Geoffrey E. Hinton，[Layer Normalization](https://arxiv.org/abs/1607.06450)，arXiv 2016（单样本特征维均值与方差归一化）。
- Richard S. Sutton、Andrew G. Barto，[Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)（第 2 版），MIT Press，2018，第 13.4 节 REINFORCE with Baseline；Zhihong Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，arXiv 2024（GRPO 组内蒙特卡洛采样均值基线与标准差归一化）。
