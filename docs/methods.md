# Methods

## 1. The model

There are $k$ levers, each off ($x = -1$) or on ($x = +1$): a sentence in the prompt, an example, a temperature. A version of the prompt is a row $x \in \lbrace -1, 1 \rbrace^k$. Item $j$ is one test question. The score is

$$Y_{xj} = \mu(x) + b_j + g_j(x) + \varepsilon_{xj}$$

with $\mu(x)$ the expected score of version $x$, $b_j$ the difficulty of the item, $g_j(x)$ the way in which the item reacts to the version, and $\varepsilon$ the randomness of the model (none at temperature 0). Items are a random sample of the questions of interest.

The effect of a set $S$ of levers is $\beta_S = 2^{1-k} \sum_x \mu(x) \prod_{i \in S} x_i$. For a single lever it is the mean score with it minus the mean score without it, averaged over all settings of the others.

## 2. The plans

**Fractions.** A regular fraction $2^{k-p}$ takes all combinations of $k - p$ levers and sets the others to products of these, the generators. The products that are constant over the plan are the *words*. Two effects are aliased if their product is a word. The length of the shortest word is the resolution: III confuses single levers with pairs, IV only pairs with pairs, V only pairs with triples. The stored generators are those of minimum aberration. The tests verify orthogonality, all words and the resolutions.

**Plackett–Burman.** 12, 20 or 24 runs for up to $n-1$ levers. A single lever is not aliased with any pair, but has correlation $\pm 1/3$ (12 runs) with many of them. Real interactions therefore leak into the single effects.

**Foldover.** Adding the mirror image $-X$ removes all words of odd length and turns resolution III into IV.

## 3. Estimates and errors

All versions answer the same items. For item $j$ the contrast $c_j = \tfrac{2}{n} \sum_{x} \prod_{i\in S} x_i\thinspace  Y_{xj}$ does not contain $b_j$, because the columns sum to zero. The estimate is the mean of $c_1, \dots, c_m$ and its standard error is $\mathrm{sd}(c_j)/\sqrt m$, with $m - 1$ degrees of freedom. This covers $g_j$ and $\varepsilon$ and needs neither normal scores nor equal variances. The p-values are adjusted by Holm's method over all effects that can be told apart.

If only one number per version is known, the errors come from Lenth's pseudo standard error: $s_0 = 1.5\thinspace \mathrm{median}|c|$, then 1.5 times the median of those $|c| < 2.5 s_0$. It assumes that most effects are small.

**At temperature 0, repeating a question gives nothing.** The model returns the same answer, $\varepsilon = 0$, and what remains is the variation between items. Only more items help.

## 4. How many calls does it save?

Let $\sigma^2$ be the variance of one answer after the item difficulty is removed, and $N$ the number of calls.

- *Factorial, full or fraction:* every lever compares $N/2$ answers with $N/2$. Variance $4\sigma^2/N$.
- *One lever at a time, equal numbers:* $k + 1$ versions with $N/(k+1)$ answers. Variance $2 (k+1) \sigma^2 / N$.
- *One lever at a time, large baseline:* the baseline gets $\sqrt k$ times as many answers as each version, which is optimal. Variance $(1 + \sqrt k)^2 \sigma^2/N$.

So one at a time needs $(k+1)/2$ times, or at best $(1+\sqrt k)^2/4$ times, as many calls. With $k = 7$ the factorial saves 75 % (or 70 %).

The variance of the factorial does not depend on the number of versions. **A fraction does not need fewer calls than the full factorial for the same precision.** It needs fewer versions to write and to check, and leaves more items per version.

One at a time estimates the effect of a lever when all others are off. The factorial averages over the others. If levers replace each other, the two are different questions.

## 5. The pretend model

$P(\text{right}) = \mathrm{logit}^{-1}(0.3 + b_j + 0.7\thinspace s + 0.5\thinspace e - 0.4\thinspace t - 0.5\thinspace s e)$ with $s, e, t \in \lbrace 0, 1\rbrace$ for steps, examples and temperature, four levers without effect, and $b_j \sim N(0, 1.5^2)$. Expected scores are integrated over $b_j$ by Gauss–Hermite quadrature and checked by simulation.
