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

// Values below were produced with a 60-digit reference integration of the
// standard normal density, so they are exact to well beyond double precision.
it('test logMass near the mean', () => {
  expect.assertions(6);
  const d = gaussian(0, 1);
  expect(d.logMass(-1, 1)).toBeCloseTo(-0.3817151463021261, 12);
  expect(d.logMass(-2, 2)).toBeCloseTo(-0.04656791229239016, 12);
  expect(d.logMass(0, 1)).toBeCloseTo(-1.0748623268620714, 12);
  expect(d.logMass(-3, 0)).toBeCloseTo(-0.6958506276454213, 12);
  expect(d.logMass(-0.5, 0.5)).toBeCloseTo(-0.9599163336956223, 12);
  expect(d.logMass(0, 3)).toBeCloseTo(-0.6958506276454213, 12);
});

it('test logMass stays finite in the far tail', () => {
  expect.assertions(7);
  const d = gaussian(0, 1);
  // Both cumulative values are already exactly 0 / 1 here.
  expect(d.cdf(40) - d.cdf(39.999999)).toBe(0);
  expect(d.logMass(40, 40.000001)).toBeCloseTo(-814.7344690936271, 9);
  expect(d.logMass(-40, -39.999999)).toBeCloseTo(-814.7344290936272, 9);
  expect(d.logMass(20, 20.000001)).toBeCloseTo(-214.7344590901245, 9);
  expect(d.logMass(100, 100.0000001)).toBeCloseTo(-5017.037039243527, 8);
  // Distinct windows keep distinct finite values.
  expect(d.logMass(100, 100.0000001)).not.toBe(d.logMass(100, 100.0000002));
  expect(Number.isFinite(d.logMass(20, 20.000001))).toBe(true);
});

it('test logMass of very wide and unbounded windows', () => {
  expect.assertions(7);
  const d = gaussian(0, 1);
  expect(d.logMass(0, Infinity)).toBeCloseTo(-Math.log(2), 14);
  expect(d.logMass(-Infinity, 0)).toBeCloseTo(-Math.log(2), 14);
  expect(d.logMass(-Infinity, Infinity)).toBe(0);
  expect(d.logMass(3, Infinity)).toBeCloseTo(-6.607726221510349, 12);
  expect(d.logMass(-Infinity, -3)).toBeCloseTo(-6.607726221510349, 12);
  expect(d.logMass(1e6, 1000001)).toBeCloseTo(-500000000014.73444, 6);
  expect(d.logMass(-1e6, -999999)).toBeCloseTo(-499999000015.23444, 6);
});

it('test logMass is additive over adjacent windows', () => {
  expect.assertions(4);
  const logAdd = (u, v) => {
    const m = Math.max(u, v);
    return m + Math.log(Math.exp(u - m) + Math.exp(v - m));
  };
  const d = gaussian(0, 1);
  const pairs = [
    [-40, -39.999999, -39.999995],
    [3, 4, 4.000000001],
    [-2, -0.5, 3],
    [-100, -99.9, -99.85],
  ];
  pairs.forEach(([a, mid, b]) => {
    const whole = d.logMass(a, b);
    const parts = logAdd(d.logMass(a, mid), d.logMass(mid, b));
    expect(Math.abs(whole - parts)).toBeLessThan(1e-12);
  });
});

it('test logMass mirrors with the distribution and the window', () => {
  expect.assertions(4);
  const d = gaussian(2.5, 3);
  const mirrored = gaussian(-2.5, 3);
  const windows = [
    [3, 4],
    [-40, -39.999999],
    [0.1, 0.2],
    [-2, 5],
  ];
  windows.forEach(([a, b]) => {
    expect(d.logMass(a, b)).toBeCloseTo(mirrored.logMass(-b, -a), 12);
  });
});

it('test logMass respects non-standard mean and variance', () => {
  expect.assertions(5);
  const s = Math.sqrt(0.013);
  const d = gaussian(-3.7, 0.013);
  // Same standardized window as gaussian(0, 1).logMass(-40, -39.999999).
  expect(d.logMass(-3.7 - 40 * s, -3.7 - 39.999999 * s))
    .toBeCloseTo(-814.7344290936272, 9);
  const wide = gaussian(2.5, 100);
  expect(wide.logMass(2.5, 2.5 + 10)).toBeCloseTo(-1.0748623268620714, 12);
  expect(wide.logMass(2.5 + 10, 2.5 + 20))
    .toBeCloseTo(-1.9957982691807554, 12);
  expect(gaussian(3.5, 4).logMass(3.5, 5.5))
    .toBeCloseTo(-1.0748623268620714, 12);
  expect(gaussian(3.5, 4).logMass(5.5, 7.5))
    .toBeCloseTo(-1.9957982691807554, 12);
});

it('test logMass degenerate and reversed windows', () => {
  expect.assertions(6);
  const d = gaussian(0, 1);
  expect(d.logMass(2, 2)).toBe(-Infinity);
  expect(d.logMass(3, 2)).toBeCloseTo(d.logMass(2, 3), 14);
  expect(d.logMass(NaN, 1)).toBeNaN();
  expect(d.logMass(0, NaN)).toBeNaN();
  expect(d.logMass(Infinity, Infinity)).toBe(-Infinity);
  expect(d.logMass(-Infinity, -Infinity)).toBe(-Infinity);
});

it('test logMass agrees with cdf where cdf is accurate', () => {
  expect.assertions(5);
  const d = gaussian(0, 1);
  // cdf() keeps its existing erfc approximation, accurate to about 1e-7.
  [[-1, 1], [-0.5, 0.5], [0, 1], [-2, 0.5], [0.5, 2]].forEach(([a, b]) => {
    expect(Math.exp(d.logMass(a, b))).toBeCloseTo(d.cdf(b) - d.cdf(a), 6);
  });
});

it('test logMass leaves the single-point interface intact', () => {
  expect.assertions(4);
  const d = gaussian(0, 1);
  expect(d.pdf(0)).toBeCloseTo(0.398942, 6);
  expect(d.cdf(0)).toBeCloseTo(0.5, 7);
  expect(d.cdf(1)).toBeCloseTo(0.8413447, 6);
  expect(typeof d.logMass).toBe('function');
});

