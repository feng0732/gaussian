[![Version](https://img.shields.io/npm/v/gaussian)](https://www.npmjs.com/package/gaussian)
[![Tests](https://github.com/errcw/gaussian/workflows/tests/badge.svg)](https://github.com/errcw/gaussian/actions/workflows/tests.yml)
[![Coverage Status](https://coveralls.io/repos/github/errcw/gaussian/badge.svg?branch=master)](https://coveralls.io/github/errcw/gaussian?branch=master)
[![Downloads](https://img.shields.io/npm/dy/gaussian)](https://www.npmjs.com/package/gaussian)

# gaussian

A JavaScript model of the [Normal](http://en.wikipedia.org/wiki/Normal_distribution)
(or Gaussian) distribution.

## API

### Creating a Distribution

```javascript
var gaussian = require('gaussian');
var distribution = gaussian(mean, variance);
// Take a random sample using inverse transform sampling method.
var sample = distribution.ppf(Math.random());
```

### Properties

- `mean`: the mean (μ) of the distribution
- `variance`: the variance (σ^2) of the distribution
- `standardDeviation`: the standard deviation (σ) of the distribution

### Probability Functions

- `pdf(x)`: the probability density function, which describes the probability
  of a random variable taking on the value _x_
- `cdf(x)`: the cumulative distribution function, which describes the
  probability of a random variable falling in the interval (−∞, _x_]
- `ppf(x)`: the percent point function, the inverse of _cdf_

### Combination Functions

- `mul(d)`: returns the product distribution of this and the given distribution; equivalent to `scale(d)` when d is a constant
- `div(d)`: returns the quotient distribution of this and the given distribution; equivalent to `scale(1/d)` when d is a constant
- `add(d)`: returns the result of adding this and the given distribution's means and variances
- `sub(d)`: returns the result of subtracting this and the given distribution's means and variances
- `scale(c)`: returns the result of scaling this distribution by the given constant

### Generation Function

- `random(n)`: returns an array of generated `n` random samples correspoding to the Gaussian parameters.

## Joint and constrained sampling

A single `gaussian` models one scalar component. When several components each
have their own variance but also have to add up (or otherwise combine) to a
fixed value, draw from their *joint* distribution conditioned on the linear
equations `A x = b`. The samples follow the Gaussian conditional distribution
`N(μ_c, Σ_c)` with

```
μ_c = μ + Σ Aᵀ (A Σ Aᵀ)⁺ (b − A μ)
Σ_c = Σ − Σ Aᵀ (A Σ Aᵀ)⁺ A Σ
```

where `⁺` is the pseudo-inverse, so duplicated (compatible) constraints are
accepted. Every returned sample is projected back onto `A x = b`, which keeps
the constraint residual at the level of floating point rounding.

```javascript
var gaussian = require('gaussian');

// Independent components: means 1, 2, 3 with variances 1, 4, 0.5.
var joint = gaussian.joint([1, 2, 3], [1, 4, 0.5]);

// Samples satisfying x1 + x2 + x3 = 6.
var samples = joint.random(100000, [[1, 1, 1]], [6]);
samples[0].every(function(x, i) { /* x[0] + x[1] + x[2] is 6 */ });

// The conditional distribution itself is available for inspection.
var conditional = joint.conditional([[1, 1, 1]], [6]);
conditional.mean;        // μ_c
conditional.covariance;  // Σ_c
```

### Joint distribution constructors

- `gaussian.joint(means, variances)`: independent components from matched mean
  and variance arrays (also accepts an array of `{mean, variance}` objects).
- `gaussian.multivariate(mean, covariance)`: an explicit mean vector and
  covariance matrix, for correlated components. The matrix may be positive
  semidefinite (singular); directions with zero variance are simply constants.
- `gaussian.conditional(means, variances, constraints)`: shorthand for
  `gaussian.joint(means, variances).conditional(constraints)`.

### Sampling with constraints

- `distribution.random(n)`: `n` samples from the joint distribution.
- `distribution.random(n, constraints)`: `n` samples from the conditional
  distribution. A third argument may be a random source.
- `distribution.random(n, A, b[, randFn])`: the coefficient matrix and values
  passed separately.
- `distribution.random({count, constraints, randFn})`: the named form.
- `random` also accepts a random source as its second argument (as before).
- `sample(...)` and `constrainedRandom(...)` are aliases of `random(...)`.

Constraints may be given as `{A, b}` (also `{a, rhs}`, `{coefficients, values}`,
…), as rows with the value appended (`[[c0, c1, …, cN], …]`), as a matrix plus
a value vector, or as `[{coefficients, value}, …]`.

A random source is any function returning a number in `[0, 1)`. It may legally
return `0`; that endpoint is clamped to the smallest positive double so samples
stay finite. Incompatible constraints (e.g. `x = 0` together with `x = 1`) throw
an error.

See `examples/constrained-sampling.js` for an end-to-end run that checks the
constraint residual and the empirical mean/covariance.

