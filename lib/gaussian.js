(function(exports) {

  const generateGaussian = require('./box-muller');

  // Complementary error function
  // From Numerical Recipes in C 2e p221
  var erfc = function(x) {
    var z = Math.abs(x);
    var t = 1 / (1 + z / 2);
    var r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 +
            t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
            t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    return x >= 0 ? r : 2 - r;
  };

  // Numerically stable helpers for interval log-mass.
  //
  // The interval probability cdf(b) - cdf(a) loses every significant digit in
  // the far tails: both cumulative values round to 0 or 1 and the difference
  // is exactly zero even though the window still has mass.  These helpers
  // instead work with log survival functions and integrate the hazard
  // density phi(t) / S(t) = 1 / R(t) (R the Mills ratio), which is smooth and
  // decays only like 1/t.  Windows that are narrow but far from the mean thus
  // keep a finite, accurate log mass.

  var SQRT2 = Math.sqrt(2);
  var LOG_2PI = Math.log(2 * Math.PI);
  var LOG2 = Math.log(2);
  var LOG_SQRT_PI_OVER_2 = 0.5 * Math.log(Math.PI / 2);
  var TWO_OVER_SQRT_PI = 2 / Math.sqrt(Math.PI);

  // erf(x) for 0 <= x <= 1.5 from the Maclaurin series.
  var erfSeries = function(x) {
    var x2 = x * x;
    var term = x;
    var sum = x;
    for (var n = 1; n <= 300; n++) {
      term *= -x2 / n;
      var add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) <= 1e-17 * Math.abs(sum)) { break; }
    }
    return TWO_OVER_SQRT_PI * sum;
  };

  // log R(x) for x >= 1.5 with
  //   R(x) = e^{x^2/2} * integral_x^inf e^{-t^2/2} dt = S(x) / phi(x),
  // the Mills ratio, via its continued fraction 1/(x + 1/(x + 2/(x + ...))).
  // Convergence slows as x approaches the 1.5 cutoff from above, where about
  // 150 terms reach double precision; for larger x far fewer terms suffice.
  var millsLog = function(x) {
    var terms = x < 3 ? 160 : (x < 6 ? 40 : 20);
    var f = 0;
    for (var k = terms; k >= 1; k--) {
      f = k / (x + f);
    }
    return -Math.log(x + f);
  };

  // log R(x) for x >= 0.
  var logMills = function(x) {
    if (x < 1.5) {
      return LOG_SQRT_PI_OVER_2 + Math.log(1 - erfSeries(x / SQRT2)) +
          0.5 * x * x;
    }
    return millsLog(x);
  };

  // log of the standard normal survival function S(z) = P(Z > z), z >= 0.
  var logSurvival = function(z) {
    if (z === Infinity) { return -Infinity; }
    return -0.5 * z * z - 0.5 * LOG_2PI + logMills(z);
  };

  // Five-point Gauss-Legendre nodes and weights on [-1, 1].
  var GL_NODES = [
    -0.9061798459386640, -0.5384693101056831, 0,
    0.5384693101056831, 0.9061798459386640
  ];
  var GL_WEIGHTS = [
    (322 - 13 * Math.sqrt(70)) / 900,
    (322 + 13 * Math.sqrt(70)) / 900,
    128 / 225,
    (322 + 13 * Math.sqrt(70)) / 900,
    (322 - 13 * Math.sqrt(70)) / 900
  ];

  // integral_{z1}^{z2} 1 / R(t) dt for 0 <= z1 < z2.
  //
  // By the identity d/dt log S(t) = -phi(t) / S(t) = -1 / R(t), this is
  // exactly log(S(z1) / S(z2)) >= 0.  Every term is a positive ordinary
  // number (1 / R never exceeds sqrt(2 / pi)), so the sum is free of
  // cancellation.
  var hazardIntegral = function(z1, z2) {
    var panels = Math.max(1, Math.ceil((z2 - z1) / 0.5));
    var h = (z2 - z1) / panels;
    var half = 0.5 * h;
    var total = 0;
    for (var p = 0; p < panels; p++) {
      var mid = z1 + (p + 0.5) * h;
      for (var i = 0; i < 5; i++) {
        total += half * GL_WEIGHTS[i] *
            Math.exp(-logMills(mid + half * GL_NODES[i]));
      }
    }
    return total;
  };

  // log(1 - e^x) for x <= 0, accurate even when e^x is tiny.
  var log1mexp = function(x) {
    if (x > -1e-8) {
      // log(1 - e^x) = log(-x) + x/2 + x^2/24 + ... ; the first term leads.
      return Math.log(-x) + 0.5 * x;
    }
    if (x === -Infinity) { return 0; }
    return Math.log(-Math.expm1(x));
  };

  // erf(x) for x >= 0, without forming 1 - (tiny) from the far tail.
  var erfPositive = function(x) {
    if (x < 1.5) { return erfSeries(x); }
    // erf(x) = 1 - erfc(x) and erfc(x) = 2 * S(x * sqrt(2)).
    var logErfc = LOG2 + logSurvival(x * SQRT2);
    if (logErfc < -37) { return 1; }
    return 1 - Math.exp(logErfc);
  };

  // log Phi(z), the log of the standard normal cumulative distribution.
  var logCdf = function(z) {
    if (z < 0) { return logTailWindow(-z, Infinity); }
    if (z === Infinity) { return 0; }
    return log1mexp(logSurvival(z));
  };

  // log mass of the upper-tail window [z1, z2] with 0 <= z1 < z2 <= Infinity.
  var logTailWindow = function(z1, z2) {
    if (z2 === Infinity) { return logSurvival(z1); }
    var logS1 = logSurvival(z1);
    var gap;
    if (z2 - z1 <= 64) {
      gap = hazardIntegral(z1, z2);
    } else {
      gap = logS1 - logSurvival(z2);
    }
    if (!(gap > 0)) { return -Infinity; }
    return logS1 + log1mexp(-gap);
  };

  // Inverse complementary error function
  // From Numerical Recipes 3e p265
  var ierfc = function(x) {
    if (x >= 2) { return -100; }
    if (x <= 0) { return 100; }

    var xx = (x < 1) ? x : 2 - x;
    var t = Math.sqrt(-2 * Math.log(xx / 2));

    var r = -0.70711 * ((2.30753 + t * 0.27061) /
            (1 + t * (0.99229 + t * 0.04481)) - t);

    for (var j = 0; j < 2; j++) {
      var err = erfc(r) - xx;
      r += err / (1.12837916709551257 * Math.exp(-(r * r)) - r * err);
    }

    return (x < 1) ? r : -r;
  };

  // Models the normal distribution
  var Gaussian = function(mean, variance) {
    if (variance <= 0) {
      throw new Error('Variance must be > 0 (but was ' + variance + ')');
    }
    this.mean = mean;
    this.variance = variance;
    this.standardDeviation = Math.sqrt(variance);
  }

  // Probability density function
  Gaussian.prototype.pdf = function(x) {
    var m = this.standardDeviation * Math.sqrt(2 * Math.PI);
    var e = Math.exp(-Math.pow(x - this.mean, 2) / (2 * this.variance));
    return e / m;
  };

  // Cumulative density function
  Gaussian.prototype.cdf = function(x) {
    return 0.5 * erfc(-(x - this.mean) / (this.standardDeviation * Math.sqrt(2)));
  };

  // Natural logarithm of the probability mass in the window [a, b], i.e.
  // log(P(a <= X <= b)).
  //
  // The difference of cumulative values used by cdf() is unusable far from
  // the mean: both ends round to 0 or 1 and their difference is exactly zero
  // even when the window still carries mass.  This method works in the
  // scaled-tail domain instead, so a narrow window deep in the tail returns a
  // finite, distinguishable log mass.  Log masses are additive over adjacent
  // disjoint windows, mirror with the distribution and the window together,
  // and follow the same mean/variance conventions as every other method.
  // Returns -Infinity for a degenerate window (a === b) and NaN if either
  // endpoint is NaN; -Infinity and Infinity are accepted as open ends.
  Gaussian.prototype.logMass = function(a, b) {
    if (isNaN(a) || isNaN(b)) { return NaN; }
    if (a > b) {
      var swap = a;
      a = b;
      b = swap;
    }
    if (a === b) { return -Infinity; }
    if (a === -Infinity && b === Infinity) { return 0; }

    var sd = this.standardDeviation;
    if (a === -Infinity || b === Infinity) {
      // One open end: the mass of the window is a single tail.
      //   (-inf, b] -> Phi((b - mean) / sd)
      //   [a, inf)  -> S((a - mean) / sd) = Phi(-(a - mean) / sd)
      var z = a === -Infinity ?
          (b - this.mean) / sd :
          -((a - this.mean) / sd);
      return logCdf(z);
    }

    var za = (a - this.mean) / sd;
    var zb = (b - this.mean) / sd;
    if (!(za < zb)) { return -Infinity; }

    if (zb <= 0) {
      // Both endpoints at or below the mean: mirror onto the upper tail.
      return logTailWindow(-zb, -za);
    }
    if (za >= 0) {
      return logTailWindow(za, zb);
    }

    // The window straddles the mean.  erf is measured from zero on both
    // sides, so neither half subtracts nearly equal numbers.
    var mass = 0.5 * (erfPositive(-za / SQRT2) + erfPositive(zb / SQRT2));
    if (!(mass > 0)) { return -Infinity; }
    return Math.log(mass);
  };

  // Alias emphasising that the window, not a single point, is measured.
  Gaussian.prototype.intervalLogMass = Gaussian.prototype.logMass;

  // Percent point function
  Gaussian.prototype.ppf = function(x) {
    return this.mean - this.standardDeviation * Math.sqrt(2) * ierfc(2 * x);
  };

  // Product distribution of this and d (scale for constant)
  Gaussian.prototype.mul = function(d) {
    if (typeof(d) === "number") {
      return this.scale(d);
    }
    var precision = 1 / this.variance;
    var dprecision = 1 / d.variance;
    return fromPrecisionMean(
        precision + dprecision, 
        precision * this.mean + dprecision * d.mean);
  };

  // Quotient distribution of this and d (scale for constant)
  Gaussian.prototype.div = function(d) {
    if (typeof(d) === "number") {
      return this.scale(1 / d);
    }
    var precision = 1 / this.variance;
    var dprecision = 1 / d.variance;
    return fromPrecisionMean(
        precision - dprecision, 
        precision * this.mean - dprecision * d.mean);
  };

  // Addition of this and d
  Gaussian.prototype.add = function(d) {
    return gaussian(this.mean + d.mean, this.variance + d.variance);
  };

  // Subtraction of this and d
  Gaussian.prototype.sub = function(d) {
    return gaussian(this.mean - d.mean, this.variance + d.variance);
  };

  // Scale this by constant c
  Gaussian.prototype.scale = function(c) {
    return gaussian(this.mean * c, this.variance * c * c);
  };


  /**
   * Generate [num] random samples
   * @param {number} num
   * @param randFn - an optional function that returns a float between 0 (inclusive) and 1
   * (exclusive).  Use this if you want to pass in a random number generator other than
   * Math.random().
   * @returns {number[]}
   */
  Gaussian.prototype.random = function(num, randFn = null){
    let mean = this.mean;
    let std = this.standardDeviation;
    return Array(num).fill(0).map(() => {
      return generateGaussian(mean,std, randFn)
    })
  };

  var gaussian = function(mean, variance) {
    return new Gaussian(mean, variance);
  };

  var fromPrecisionMean = function(precision, precisionmean) {
    return gaussian(precisionmean / precision, 1 / precision);
  };

  exports(gaussian);
})
(typeof(exports) !== "undefined"
    ? function(e) { module.exports = e; }
    // istanbul ignore next
    : function(e) { this["gaussian"] = e; });

