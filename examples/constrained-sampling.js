// Demonstrates joint Gaussian sampling under linear equality constraints.
// Run with: node examples/constrained-sampling.js

const gaussian = require('../lib/gaussian');

// Deterministic unit-interval source so the run is reproducible.
function mulberry32(seed) {
  return function() {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Four instrument channels with different variances. The combined disturbance
// must satisfy two conservation laws: the plain sum, and a weighted balance.
const means = [0.5, -1, 2, 0.25];
const variances = [1, 3, 0.5, 2];
const A = [[1, 1, 1, 1], [1, -1, 0, 2]];
const b = [1, -0.5];

const joint = gaussian.joint(means, variances);
const conditional = joint.conditional(A, b);

console.log('conditional mean     :', conditional.mean);
console.log('conditional variance :', conditional.covariance.map((row, i) => row[i]));

const size = 100000;
const samples = conditional.random(size, mulberry32(2024));

let residual = 0;
for (const x of samples) {
  for (let r = 0; r < A.length; r++) {
    let sum = 0;
    for (let j = 0; j < x.length; j++) sum += A[r][j] * x[j];
    residual = Math.max(residual, Math.abs(sum - b[r]));
  }
}
console.log('max constraint residual:', residual);

// Empirical mean and covariance compared with the analytic conditional values.
const mean = new Array(means.length).fill(0);
for (const x of samples) for (let i = 0; i < mean.length; i++) mean[i] += x[i] / size;
const covariance = means.map(() => new Array(means.length).fill(0));
for (const x of samples) {
  for (let i = 0; i < means.length; i++) {
    for (let j = 0; j < means.length; j++) covariance[i][j] += (x[i] * x[j]) / size;
  }
}
for (let i = 0; i < means.length; i++) {
  for (let j = 0; j < means.length; j++) covariance[i][j] -= mean[i] * mean[j];
}

const maxStd = Math.sqrt(Math.max(...variances));
const maxVariance = Math.max(...conditional.covariance.map((row, i) => row[i]));
let meanError = 0;
let covarianceError = 0;
for (let i = 0; i < means.length; i++) {
  meanError = Math.max(meanError, Math.abs(mean[i] - conditional.mean[i]));
  for (let j = 0; j < means.length; j++) {
    covarianceError = Math.max(
      covarianceError,
      Math.abs(covariance[i][j] - conditional.covariance[i][j])
    );
  }
}
console.log('empirical mean error  :', meanError, '(limit', 0.02 * maxStd + ')');
console.log('empirical cov error   :', covarianceError, '(limit', 0.02 * maxVariance + ')');

// Repeated compatible constraints are accepted.
const duplicate = joint.conditional([[1, 1, 1, 1], [2, 2, 2, 2]], [1, 2]);
console.log('duplicate-constraint mean:', duplicate.mean);

// A legal random source may return exactly 0.
const endpoint = conditional.random(5, () => 0);
console.log('finite at source endpoint:', endpoint.every((x) => x.every(Number.isFinite)));
