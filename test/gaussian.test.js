// Tests based on values from Wolfram Alpha.
const gaussian = require('../lib/gaussian');

expect.extend({
  toEqualGaussian: (received, expected) => {
    expect(received.mean).toStrictEqual(expected.mean);
    expect(received.variance).toStrictEqual(expected.variance);
    expect(received.standardDeviation).toBeCloseTo(
      Math.sqrt(expected.variance)
    );
    return { pass: true };
  },
});

it('test properties', () => {
  expect.assertions(3);
  const d1 = gaussian(0, 1);
  expect(d1.mean).toBe(0);
  expect(d1.variance).toBe(1);
  expect(d1.standardDeviation).toBe(1);
});

it('test pdf', () => {
  expect.assertions(5);
  const d = gaussian(0, 1);
  expect(d.pdf(-2)).toBeCloseTo(0.053991);
  expect(d.pdf(-1)).toBeCloseTo(0.241971);
  expect(d.pdf(0)).toBeCloseTo(0.398942);
  expect(d.pdf(1)).toBeCloseTo(0.241971);
  expect(d.pdf(2)).toBeCloseTo(0.053991);
});

it('test cdf', () => {
  expect.assertions(5);
  const d = gaussian(0, 1);
  expect(d.cdf(-1.28155)).toBeCloseTo(0.1);
  expect(d.cdf(-0.67449)).toBeCloseTo(0.25);
  expect(d.cdf(0)).toBeCloseTo(0.5);
  expect(d.cdf(0.67449)).toBeCloseTo(0.75);
  expect(d.cdf(1.28155)).toBeCloseTo(0.9);
});

it('test ppf', () => {
  expect.assertions(5);
  const d = gaussian(0, 1);
  expect(d.ppf(0.1)).toBeCloseTo(-1.28155);
  expect(d.ppf(0.25)).toBeCloseTo(-0.67449);
  expect(d.ppf(0.5)).toBeCloseTo(0);
  expect(d.ppf(0.75)).toBeCloseTo(0.67449);
  expect(d.ppf(0.9)).toBeCloseTo(1.28155);
});

it('test mul', () => {
  expect.assertions(8);
  // Test normal mul.
  const d = gaussian(0, 1).mul(gaussian(0, 1));
  expect(d).toEqualGaussian(gaussian(0, 0.5));
  // Test scale.
  expect(gaussian(1, 1).mul(2)).toEqualGaussian(gaussian(2, 4));
});

it('test div', () => {
  expect.assertions(8);
  // Test normal div.
  const d = gaussian(1, 1).div(gaussian(1, 2));
  expect(d).toEqualGaussian(gaussian(1, 2));
  // Test scale.
  expect(gaussian(1, 1).div(1 / 2)).toEqualGaussian(gaussian(2, 4));
});

it('test mul numerical stability', () => {
  expect.assertions(10);
  // Reciprocals of representable (subnormal) variances overflow to Infinity;
  // the product must still be a finite Gaussian.
  const tiny = gaussian(10, 1e-323).mul(gaussian(20, 2e-323));
  expect(Number.isFinite(tiny.mean)).toBe(true);
  expect(Number.isFinite(tiny.variance)).toBe(true);
  expect(Number.isFinite(tiny.standardDeviation)).toBe(true);
  expect(tiny.mean).toBeCloseTo(40 / 3, 12);
  expect(tiny.variance).toBeGreaterThan(0);

  // precision * mean overflows even though precision and mean are both finite
  const huge = gaussian(1e200, 1e-200).mul(gaussian(1e200, 1e-200));
  expect(Number.isFinite(huge.mean)).toBe(true);
  expect(Number.isFinite(huge.variance)).toBe(true);
  expect(huge.mean).toBeCloseTo(1e200, 7);
  expect(huge.variance).toBeCloseTo(5e-201, 7);

  // when one factor is vastly more precise, its parameters dominate
  const dominated = gaussian(1e100, 1e-300).mul(gaussian(-1e150, 1e300));
  expect(dominated.mean).toBe(1e100);
});

it('test mul is commutative', () => {
  expect.assertions(10);
  const params = [
    [1, 1, 2, 2],
    [1e200, 1e-200, -3, 1e250],
    [10, 1e-300, 20, 2e-300],
    [-5, 1e300, 7, 1e-10],
    [0, 3, 0, 7],
  ];
  params.forEach(([m1, v1, m2, v2]) => {
    const p1 = gaussian(m1, v1).mul(gaussian(m2, v2));
    const p2 = gaussian(m2, v2).mul(gaussian(m1, v1));
    expect(p1.mean).toStrictEqual(p2.mean);
    expect(p1.variance).toStrictEqual(p2.variance);
  });
});

it('test div recovers the product factor', () => {
  expect.assertions(12);
  // (a.mul(b)).div(b) restores a, including at scales where the old
  // precision-based arithmetic overflowed
  const cases = [
    [gaussian(3.7, 2.2), gaussian(-1.3, 5.9)],
    [gaussian(3.7, 1e-300), gaussian(-1.3, 2e-300)],
    [gaussian(10, 1e-323), gaussian(20, 2e-323)],
    [gaussian(1e100, 1e-200), gaussian(-4, 1e-100)],
  ];
  cases.forEach(([a, b]) => {
    const back = a.mul(b).div(b);
    expect(Number.isFinite(back.mean)).toBe(true);
    expect(Number.isFinite(back.variance)).toBe(true);
  });
  const ordinary = gaussian(3.7, 2.2).mul(gaussian(-1.3, 5.9))
      .div(gaussian(-1.3, 5.9));
  expect(ordinary.mean).toBeCloseTo(3.7, 12);
  expect(ordinary.variance).toBeCloseTo(2.2, 12);
  const tiny = gaussian(3.7, 1e-300).mul(gaussian(-1.3, 2e-300))
      .div(gaussian(-1.3, 2e-300));
  expect(tiny.mean).toBeCloseTo(3.7, 12);
  expect(tiny.variance).toBeCloseTo(1e-300, 12);
});

it('test div rejects un-normalizable quotients', () => {
  expect.assertions(3);
  // equal precision -> zero resulting precision (used to yield Infinity/NaN)
  expect(() => gaussian(5, 1).div(gaussian(7, 1))).toThrow(Error);
  // divisor more precise than dividend -> negative resulting precision
  expect(() => gaussian(0, 1).div(gaussian(0, 0.5))).toThrow(Error);
  // equal variances at any scale
  expect(() => gaussian(5, 2).div(gaussian(7, 2))).toThrow(Error);
});

it('test mul/div relative accuracy over representable ranges', () => {
  expect.assertions(4);
  const relErr = (got, want) =>
      want === 0 ? Math.abs(got) : Math.abs((got - want) / want);
  let worstMulMean = 0;
  let worstMulVar = 0;
  let worstDivMean = 0;
  let worstDivVar = 0;
  const means = [-123.456, -1, 0, 2.5, 99];
  const variances = [1e-50, 0.01, 1, 1e20];
  means.forEach((m1) => variances.forEach((v1) => {
    means.forEach((m2) => variances.forEach((v2) => {
      const product = gaussian(m1, v1).mul(gaussian(m2, v2));
      worstMulMean = Math.max(
          worstMulMean,
          relErr(product.mean, (m1 * v2 + m2 * v1) / (v1 + v2)));
      worstMulVar = Math.max(
          worstMulVar,
          relErr(product.variance, (v1 * v2) / (v1 + v2)));
      if (v1 < v2) {
        const quotient = gaussian(m1, v1).div(gaussian(m2, v2));
        worstDivMean = Math.max(
            worstDivMean,
            relErr(quotient.mean, (m1 * v2 - m2 * v1) / (v2 - v1)));
        worstDivVar = Math.max(
            worstDivVar,
            relErr(quotient.variance, (v1 * v2) / (v2 - v1)));
      }
    }));
  }));
  expect(worstMulMean).toBeLessThanOrEqual(1e-12);
  expect(worstMulVar).toBeLessThanOrEqual(1e-12);
  expect(worstDivMean).toBeLessThanOrEqual(1e-12);
  expect(worstDivVar).toBeLessThanOrEqual(1e-12);
});

it('test rejects non-positive variances', () => {
  expect.assertions(2);
  expect(() => {
    gaussian(0, 0);
  }).toThrow(Error);
  expect(() => {
    gaussian(0, -1);
  }).toThrow(Error);
});

it('test add', () => {
  expect.assertions(4);
  expect(gaussian(1, 1).add(gaussian(1, 2))).toEqualGaussian(gaussian(2, 3));
});

it('test sub', () => {
  expect.assertions(4);
  expect(gaussian(1, 1).sub(gaussian(1, 2))).toEqualGaussian(gaussian(0, 3));
});

it('test scale', () => {
  expect.assertions(4);
  expect(gaussian(1, 1).scale(2)).toEqualGaussian(gaussian(2, 4));
});

it('test generate samples', () => {
  expect.assertions(10);
  const outcomes = gaussian(0, 0.3).random(10);
  outcomes.forEach((outcome) => expect(typeof outcome).toBe('number'));
});

it('test custom RNG', () => {
  var sillyFn = () => .5;
  const outcomes = gaussian(0, 0.3).random(2, sillyFn);
  outcomes.forEach((outcome) => expect(outcome).toBeCloseTo(-0.644894028, 8));
});

/**
 * Just a naive and simple
 */
it('test generated sample distribution', () => {
  expect.assertions(2);
  const size = 3e6;
  const outcomes = gaussian(-1, 0.65).random(size);
  const mean = (outcomes.reduce((a, m) => a + m, 0) / size) * 1.0;
  const variance =
    (outcomes.reduce((a, n) => a + Math.pow(n - mean, 2)) / size) * 1.0;
  expect(mean).toBeCloseTo(-1.0);
  expect(variance).toBeCloseTo(0.65);
});

/**
 * Coverage for gaussian.js:20
 */
it('ceils ppf >= 1', () => {
  expect.assertions(3);
  const normal = gaussian(0, 1);
  expect(normal.ppf(1)).toBe(141.4213562373095);
  expect(normal.ppf(1.1)).toBe(141.4213562373095);
  expect(normal.ppf(100)).toBe(141.4213562373095);
});

/**
 * Coverage for gaussian.js:21
 */
it('ceils ppf <= 0', () => {
  expect.assertions(4);
  const normal = gaussian(0, 1);
  expect(normal.ppf(0)).toBe(-141.4213562373095);
  expect(normal.ppf(-0)).toBe(-141.4213562373095);
  expect(normal.ppf(-0.1)).toBe(-141.4213562373095);
  expect(normal.ppf(-1)).toBe(-141.4213562373095);
});
