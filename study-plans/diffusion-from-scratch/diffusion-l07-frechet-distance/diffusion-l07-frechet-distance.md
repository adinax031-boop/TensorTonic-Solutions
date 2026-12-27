# Frechet Distance Between Feature Sets

A generative model can produce convincing individual images while covering only a small part of a dataset. Comparing the feature distributions of real and generated samples can reveal such a loss of variety. The **squared Fréchet distance** here compares Gaussian fits using their centers and the way their features vary together.

## A shift and a change in spread

In one dimension, let $\mu_a$ and $\mu_b$ be the sample means, and let $s_a$ and $s_b$ be the sample standard deviations. The covariance terms simplify because the square root of the product of two variances is the product of the standard deviations.

$$
d^2=(\mu_a-\mu_b)^2+(s_a-s_b)^2.
$$

For the observations $1,2,3$, the mean is 2 and the squared deviations sum to 2. Dividing by the two degrees of freedom gives variance 1. For $2,4,6$, the mean is 4 and the variance is $8/2=4$. The shift contributes 4 and the difference in spread contributes 1, giving a squared distance of 5.

## When features move together

Two clouds of points can have identical spreads along the horizontal and vertical axes yet tilt in opposite directions. The off-diagonal covariance entries describe that relationship. Comparing only the variances would miss it.

The matrix trace adds the diagonal entries. For a covariance matrix this measures total variance. The cross term in the distance discounts the variation shared by the two Gaussian fits, taking orientation into account.

## Why symmetry matters

A covariance matrix has nonnegative eigenvalues. Its symmetric square root keeps its principal directions and replaces each variance along them by its standard deviation. A constant feature can give a zero eigenvalue, which is valid.

Multiplying two covariance matrices need not preserve symmetry. Placing the square root of one on both sides of the other preserves symmetry and the relevant eigenvalues. This lets us measure shared variation without treating a nonsymmetric product as symmetric. When the fitted distributions match, the shared variation cancels both variance terms. Different underlying datasets can still share these first two moments.

## Common mistakes to avoid

- **Pairing rows across sets.** The fit uses each set independently and the sample counts may differ.
- **Using the population divisor.** With few observations this changes the estimated spread substantially.
- **Taking square roots entry by entry.** Individual covariance entries do not represent independent principal directions.
- **Discarding zero eigenvalues by adding noise.** The resulting fit invents variation in constant directions.