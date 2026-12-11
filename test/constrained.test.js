// Tests for joint sampling with linear equality constraints.
const gaussian = require('../lib/gaussian');

// Deterministic unit-interval PRNG so the statistical assertions are stable.
function mulberry32(seed) {
  return function() {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function maxResidual(samples, A, b) {
  let worst = 0;
  for (const x of samples) {
    for (let r = 0; r < A.length; r++) {
      let sum = 0;
      for (let j = 0; j < x.length; j++) sum += A[r][j] * x[j];
      worst = Math.max(worst, Math.abs(sum - b[r]));
    }
  }
  return worst;
}

function empirical(samples, n) {
  const size = samples.length;
  const mean = new Array(n).fill(0);
  for (const x of samples) for (let i = 0; i < n; i++) mean[i] += x[i] / size;
  const covariance = Array.from({ length: n }, () => new Array(n).fill(0));
  for (const x of samples) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) covariance[i][j] += (x[i] * x[j]) / size;
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) covariance[i][j] -= mean[i] * mean[j];
  }
  return { mean, covariance };
}

it('test conditional mean and covariance of a sum constraint', () => {
  expect.assertions(6);
  // Independent variances 1, 2, 1/2 constrained to x1 + x2 + x3 = 5.
  const joint = gaussian.joint([0, 0, 0], [1, 2, 0.5]);
  const conditional = joint.conditional([[1, 1, 1]], [5]);

  // Sigma_c = Sigma - Sigma a a^T Sigma / (a^T Sigma a), a^T Sigma a = 3.5.
  expect(conditional.mean[0]).toBeCloseTo(5 / 3.5, 14);
  expect(conditional.mean[1]).toBeCloseTo(10 / 3.5, 14);
  expect(conditional.mean[2]).toBeCloseTo(2.5 / 3.5, 14);
  expect(conditional.covariance[0][0]).toBeCloseTo(1 - 1 / 3.5, 14);
  expect(conditional.covariance[0][1]).toBeCloseTo(-2 / 3.5, 14);
  expect(conditional.covariance[0][2]).toBeCloseTo(-0.5 / 3.5, 14);
});

it('test every sample satisfies the constraint to 1e-10', () => {
  expect.assertions(2);
  const joint = gaussian.joint([1, -2, 0.5, 3], [0.7, 2.5, 1, 0.1]);
  const A = [[1, 1, 1, 1], [2, -1, 0, 0.5]];
  const b = [2.5, -1.25];
  const samples = joint.random(5000, A, b);
  expect(samples).toHaveLength(5000);
  expect(maxResidual(samples, A, b)).toBeLessThan(1e-10);
});

it('test empirical mean and covariance match the conditional distribution', () => {
  expect.assertions(3);
  const means = [0.5, -1, 2, 0.25];
  const variances = [1, 3, 0.5, 2];
  const A = [[1, 1, 1, 1], [1, -1, 0, 2]];
  const b = [1, -0.5];
  const conditional = gaussian.joint(means, variances).conditional(A, b);

  const size = 100000;
  const samples = conditional.random(size, mulberry32(2024));
  const observed = empirical(samples, means.length);

  const maxStd = Math.sqrt(Math.max(...variances));
  let maxVariance = 0;
  for (let i = 0; i < means.length; i++) {
    maxVariance = Math.max(maxVariance, conditional.covariance[i][i]);
  }

  let meanError = 0;
  let covarianceError = 0;
  for (let i = 0; i < means.length; i++) {
    meanError = Math.max(meanError, Math.abs(observed.mean[i] - conditional.mean[i]));
    for (let j = 0; j < means.length; j++) {
      covarianceError = Math.max(
        covarianceError,
        Math.abs(observed.covariance[i][j] - conditional.covariance[i][j])
      );
    }
  }

  expect(meanError).toBeLessThanOrEqual(0.02 * maxStd);
  expect(covarianceError).toBeLessThanOrEqual(0.02 * maxVariance);
  expect(maxResidual(samples, A, b)).toBeLessThan(1e-10);
});

it('test repeated compatible constraints are accepted', () => {
  expect.assertions(5);
  const joint = gaussian.joint([0, 0, 0], [1, 1, 1]);
  const A = [[1, 1, 1], [1, 1, 1], [2, 2, 2]];
  const b = [3, 3, 6];
  const conditional = joint.conditional(A, b);
  expect(conditional.mean[0]).toBeCloseTo(1, 14);
  expect(conditional.mean[1]).toBeCloseTo(1, 14);
  expect(conditional.mean[2]).toBeCloseTo(1, 14);
  const samples = conditional.random(1000);
  expect(maxResidual(samples, A, b)).toBeLessThan(1e-10);
  // Conditioning on the duplicated set equals conditioning on the unique row.
  expect(conditional.covariance[0][0]).toBeCloseTo(2 / 3, 14);
});

it('test incompatible constraints fail clearly', () => {
  expect.assertions(1);
  const joint = gaussian.joint([0, 0], [1, 1]);
  expect(() => joint.conditional([[1, 1], [1, 1]], [0, 1])).toThrow(/incompatible/i);
});

it('test legal random sources always produce finite samples', () => {
  expect.assertions(6);
  const joint = gaussian.joint([0, 0], [1, 1]);
  const conditional = joint.conditional([[1, -1]], [0]);

  for (const value of [0, 0.5, 0.999999999999]) {
    const samples = conditional.random(50, () => value);
    expect(samples.every((x) => x.every(Number.isFinite))).toBe(true);
    expect(maxResidual(samples, [[1, -1]], [0])).toBeLessThan(1e-10);
  }
});

it('test standalone joint sampling keeps components independent', () => {
  expect.assertions(3);
  const size = 100000;
  const samples = gaussian.joint([1, -2], [2, 0.5]).random(size, mulberry32(7));
  const observed = empirical(samples, 2);
  expect(observed.mean[0]).toBeCloseTo(1, 1);
  expect(observed.mean[1]).toBeCloseTo(-2, 1);
  expect(observed.covariance[0][1]).toBeCloseTo(0, 1);
});

it('test existing independent sampling is unchanged', () => {
  expect.assertions(12);
  const distribution = gaussian(0, 0.3);
  const outcomes = distribution.random(10);
  expect(outcomes).toHaveLength(10);
  outcomes.forEach((outcome) => expect(typeof outcome).toBe('number'));
  expect(distribution.random(2, () => 0.5)[0]).toBeCloseTo(-0.644894028, 8);
});

it('test constraint shapes and call forms', () => {
  expect.assertions(8);
  const joint = gaussian.joint([0, 0, 0], [1, 1, 1]);
  const sum = (x) => x[0] + x[1] + x[2];
  const shapes = [
    [[1, 1, 1, 3]],
    [[[1, 1, 1]], [3]],
    [[1, 1, 1], [3]],
    { A: [[1, 1, 1]], b: [3] },
    { coefficients: [[1, 1, 1]], values: [3] },
    [{ coefficients: [1, 1, 1], value: 3 }],
    { constraints: [[1, 1, 1, 3]] },
  ];
  for (const shape of shapes) {
    expect(sum(joint.random(1, shape)[0])).toBeCloseTo(3, 12);
  }
  expect(sum(joint.random(2, [[1, 1, 1]], [3])[0])).toBeCloseTo(3, 12);
});

it('test correlated covariance and named sampling options', () => {
  expect.assertions(6);
  const correlated = gaussian.multivariate([0, 0], [[2, 1], [1, 2]]);
  // a = [1, -1] is orthogonal to the dominant eigenvector, so conditioning
  // leaves exactly the variance along [1, 1].
  const conditional = correlated.conditional([[1, -1]], [0]);
  expect(conditional.covariance[0][0]).toBeCloseTo(1.5, 10);
  expect(conditional.covariance[0][1]).toBeCloseTo(1.5, 10);
  const samples = correlated.random({ count: 3, constraints: [[1, -1, 0]] });
  expect(samples).toHaveLength(3);
  samples.forEach((x) => expect(x[0] - x[1]).toBeCloseTo(0, 12));
});

it('test aliases and objects of distributions', () => {
  expect.assertions(4);
  const joint = gaussian.joint([gaussian(0, 1), gaussian(5, 2)]);
  expect(joint.mean).toEqual([0, 5]);
  expect(joint.sample(2, [[1, 1, 5]])[0].reduce((a, b) => a + b)).toBeCloseTo(5, 12);
  expect(joint.constrainedRandom(2).length).toBe(2);
  expect(gaussian.conditional([0, 0], [1, 1], [[1, 1]], [0]).mean).toEqual([0, 0]);
});

it('test all constraints fixed gives a deterministic point', () => {
  expect.assertions(2);
  const conditional = gaussian
    .joint([0, 0, 0], [1, 2, 3])
    .conditional([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 2, 3]);
  const samples = conditional.random(10);
  expect(samples.every((x) => x[0] === 1 && x[1] === 2 && Math.abs(x[2] - 3) < 1e-12))
    .toBe(true);
  expect(conditional.covariance.flat().every((v) => v === 0)).toBe(true);
});

it('test invalid inputs are rejected', () => {
  const joint = gaussian.joint([0, 0], [1, 1]);
  expect(() => gaussian.joint([0, 0], [1])).toThrow(/same length/);
  expect(() => gaussian.joint([0], [0])).toThrow(/Variance must be > 0/);
  expect(() => gaussian.multivariate([0, 0], [[1, 0.5], [0.2, 1]])).toThrow(/symmetric/);
  expect(() => gaussian.multivariate([0, 0], [[1, 2], [2, 1]])).toThrow(/semidefinite/);
  expect(() => joint.random(-1)).toThrow(/non-negative/);
  expect(() => joint.random(2, [], 'not-a-function')).toThrow();
  expect(() => joint.conditional([[1, 1, 0]], [0])).toThrow(/coefficients/);
  expect(() => joint.conditional([[1, 1], [2, 2]], [0, 1])).toThrow(/incompatible/);
  expect(() => joint.conditional([[1, 0], [0, 1]], [0])).toThrow(/does not match/);
});

