/**
 * Joint (multivariate) Gaussian sampling, including sampling conditioned on
 * linear equality constraints A x = b.
 *
 * `random(n, constraints)` draws from the Gaussian conditional distribution
 *
 *   mu_c    = mu + Sigma A^T (A Sigma A^T)^+ (b - A mu)
 *   Sigma_c = Sigma - Sigma A^T (A Sigma A^T)^+ A Sigma
 *
 * The pseudo-inverse lets `A` be rank deficient, so repeated (compatible)
 * constraints work.  Internally the problem is solved in the whitened
 * coordinates of `Sigma`, which avoids subtracting two nearly equal
 * covariance matrices.  Every returned sample is projected back onto the
 * constraint set, removing the last floating point error from A x - b.
 */

(function(exports) {

  var EPSILON = 2.220446049250313e-16;

  // Relative cut-off used when deciding which singular values are numerical
  // zero.  It only drops directions far below observable accuracy.
  var ZERO_SINGULAR_VALUE = 1e-12;

  // ---------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------

  function isFiniteNumber(x) {
    return typeof x === 'number' && isFinite(x);
  }

  function checkFiniteVector(values, label) {
    if (!Array.isArray(values)) {
      throw new TypeError(label + ' must be an array of numbers');
    }
    for (var i = 0; i < values.length; i++) {
      if (!isFiniteNumber(values[i])) {
        throw new TypeError(label + '[' + i + '] must be a finite number (but was ' +
          values[i] + ')');
      }
    }
    return values;
  }

  // Maps a draw from a random source onto (0, 1].  A legal source returns
  // numbers in [0, 1); mapping the possible boundary value 0 to the smallest
  // positive double keeps log() finite, so samples never become Infinity/NaN.
  function clampUnit(x) {
    x = Number(x);
    if (!isFinite(x) || x <= 0) { return Number.MIN_VALUE; }
    if (x > 1) { return 1; }
    return x;
  }

  // Maps a draw onto [0, 1), wrapping non-finite or out-of-range values.
  function clampPhase(x) {
    x = Number(x);
    if (!isFinite(x)) { return 0; }
    x = x - Math.floor(x);
    if (x < 0) { x += 1; }
    return x;
  }

  function zeros(rows, cols) {
    var out = new Array(rows);
    for (var i = 0; i < rows; i++) {
      var row = new Array(cols);
      for (var j = 0; j < cols; j++) { row[j] = 0; }
      out[i] = row;
    }
    return out;
  }

  function identity(n) {
    var out = zeros(n, n);
    for (var i = 0; i < n; i++) { out[i][i] = 1; }
    return out;
  }

  function copyMatrix(matrix) {
    var out = new Array(matrix.length);
    for (var i = 0; i < matrix.length; i++) { out[i] = matrix[i].slice(); }
    return out;
  }

  function dot(a, b) {
    var sum = 0;
    for (var i = 0; i < a.length; i++) { sum += a[i] * b[i]; }
    return sum;
  }

  // Compensated (Neumaier) summation of a[i] * b[i] - target.  The constraint
  // residual is evaluated this way so that long dot products do not lose the
  // small digits that decide whether the residual is below tolerance.
  function compensatedResidual(a, b, target) {
    var sum = 0;
    var compensation = 0;
    for (var i = 0; i < a.length; i++) {
      var product = a[i] * b[i];
      var t = sum + product;
      compensation += Math.abs(sum) >= Math.abs(product)
        ? (sum - t) + product
        : (product - t) + sum;
      sum = t;
    }
    var total = sum - target;
    var t2 = total + compensation;
    compensation = Math.abs(total) >= Math.abs(compensation)
      ? (total - t2) + compensation
      : (compensation - t2) + total;
    return t2;
  }

  function infinityNorm(vector) {
    var max = 0;
    for (var i = 0; i < vector.length; i++) {
      var v = Math.abs(vector[i]);
      if (v > max) { max = v; }
    }
    return max;
  }

  function firstDefined(values) {
    for (var i = 0; i < values.length; i++) {
      if (values[i] !== undefined && values[i] !== null) { return values[i]; }
    }
    return undefined;
  }

  /**
   * A Box-Muller normal source.  Two standard normal variates are produced per
   * pair of uniform draws; the spare one is buffered for the next call.
   */
  function createNormalSource(randFn) {
    var spare = null;
    return function() {
      if (spare !== null) {
        var buffered = spare;
        spare = null;
        return buffered;
      }
      var u1 = clampUnit(randFn());
      var u2 = clampPhase(randFn());
      var radius = Math.sqrt(-2 * Math.log(u1));
      var angle = 2 * Math.PI * u2;
      var z0 = radius * Math.cos(angle);
      spare = radius * Math.sin(angle);
      return z0;
    };
  }

  // ---------------------------------------------------------------------
  // Symmetric eigen decomposition (cyclic Jacobi)
  // ---------------------------------------------------------------------

  /**
   * Eigen decomposition of a real symmetric matrix.
   * Returns {values, vectors}, values sorted descending, vectors as columns,
   * so that matrix = V diag(values) V^T.
   */
  function symmetricEigen(matrix) {
    var n = matrix.length;
    if (n === 0) { return { values: [], vectors: [] }; }

    var a = copyMatrix(matrix);
    var v = identity(n);
    var scale = 0;
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var magnitude = Math.abs(a[i][j]);
        if (magnitude > scale) { scale = magnitude; }
      }
    }
    if (scale === 0) {
      return { values: new Array(n).fill(0), vectors: v };
    }
    var skipThreshold = EPSILON * scale;

    for (var sweep = 0; sweep < 100; sweep++) {
      var rotated = false;
      for (var p = 0; p < n - 1; p++) {
        for (var q = p + 1; q < n; q++) {
          var apq = a[p][q];
          if (Math.abs(apq) <= skipThreshold) { continue; }

          var tau = (a[q][q] - a[p][p]) / (2 * apq);
          var t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
          var c = 1 / Math.sqrt(1 + t * t);
          var s = t * c;

          // A <- J^T A J, with J = [[c, s], [-s, c]] in the (p, q) plane.
          for (var k = 0; k < n; k++) {
            var akp = a[k][p];
            var akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[k][q] = s * akp + c * akq;
          }
          for (k = 0; k < n; k++) {
            var apk = a[p][k];
            var aqk = a[q][k];
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
          }
          for (k = 0; k < n; k++) {
            var vkp = v[k][p];
            var vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
          }
          rotated = true;
        }
      }
      if (!rotated) { break; }
    }

    var values = new Array(n);
    var order = new Array(n);
    for (i = 0; i < n; i++) {
      values[i] = a[i][i];
      order[i] = i;
    }
    order.sort(function(lhs, rhs) { return values[rhs] - values[lhs]; });

    var sortedValues = new Array(n);
    var sortedVectors = zeros(n, n);
    for (i = 0; i < n; i++) {
      sortedValues[i] = values[order[i]];
      for (var row = 0; row < n; row++) {
        sortedVectors[row][i] = v[row][order[i]];
      }
    }
    return { values: sortedValues, vectors: sortedVectors };
  }

  function eigenColumn(eigen, index) {
    var n = eigen.values.length;
    var column = new Array(n);
    for (var i = 0; i < n; i++) { column[i] = eigen.vectors[i][index]; }
    return column;
  }

  /**
   * Minimum-norm least squares solution of M x = rhs for symmetric PSD M, given
   * its eigen decomposition.  Returns the solution and the residual rhs - M x.
   */
  function pseudoSolve(eigen, rhs, tolerance) {
    var n = eigen.values.length;
    var solution = new Array(n).fill(0);
    var residual = rhs.slice();
    var maxValue = n ? Math.max(0, eigen.values[0]) : 0;
    var threshold = maxValue > 0 ? tolerance * maxValue : 0;

    for (var j = 0; j < n; j++) {
      var value = eigen.values[j];
      if (value <= threshold) { continue; }
      var u = eigenColumn(eigen, j);
      var coefficient = dot(u, rhs) / value;
      if (coefficient === 0) { continue; }
      for (var i = 0; i < n; i++) {
        solution[i] += coefficient * u[i];
        residual[i] -= coefficient * value * u[i];
      }
    }
    return { solution: solution, residual: residual };
  }

  /**
   * Symmetrises a covariance matrix, rejecting a genuinely asymmetric input.
   */
  function symmetrise(matrix, n) {
    var out = zeros(n, n);
    var maxAsymmetry = 0;
    var norm = 0;
    for (var i = 0; i < n; i++) {
      for (var j = i; j < n; j++) {
        var value = 0.5 * (matrix[i][j] + matrix[j][i]);
        out[i][j] = value;
        out[j][i] = value;
        var asymmetry = Math.abs(matrix[i][j] - matrix[j][i]);
        if (asymmetry > maxAsymmetry) { maxAsymmetry = asymmetry; }
        if (Math.abs(matrix[i][j]) > norm) { norm = Math.abs(matrix[i][j]); }
      }
    }
    if (maxAsymmetry > 1e-8 * Math.max(norm, Number.MIN_VALUE)) {
      throw new Error('Covariance matrix must be symmetric');
    }
    return out;
  }

  // ---------------------------------------------------------------------
  // Constraint parsing
  // ---------------------------------------------------------------------

  function checkRow(row, n, index) {
    if (!Array.isArray(row) || row.length !== n) {
      throw new TypeError('Constraint row ' + index + ' must contain ' + n +
        ' coefficients');
    }
    for (var i = 0; i < n; i++) {
      if (!isFiniteNumber(row[i])) {
        throw new TypeError('Constraint coefficient [' + index + '][' + i +
          '] must be a finite number');
      }
    }
    return row.slice();
  }

  /**
   * Normalises the accepted constraint shapes to canonical {A, b}.
   *
   *   {A: [[...]], b: [...]}                       also {a, coefficients, rhs, ...}
   *   [[c0, ..., cN], ...]                         each row ends with its value
   *   [c0, c1, ...], value                         one constraint
   *   [[c0, ...], ...], [v0, ...]                  matrix plus values
   *   [{coefficients: [...], value: v}, ...]       per-constraint objects
   *
   * Rows are then scaled to unit length (with their value scaled the same
   * way), which keeps the least squares problem well conditioned regardless of
   * the units the caller used.
   */
  function normalizeConstraints(input, rhs, n) {
    var canonical = parseConstraints(input, rhs, n);
    for (var i = 0; i < canonical.A.length; i++) {
      var row = canonical.A[i];
      var norm = Math.sqrt(dot(row, row));
      if (norm === 0) { continue; }  // 0 x = b is checked by the solver
      for (var j = 0; j < n; j++) { row[j] /= norm; }
      canonical.b[i] /= norm;
    }
    return canonical;
  }

  function parseConstraints(input, rhs, n) {
    if (input === null || input === undefined) {
      return { A: [], b: [] };
    }

    if (typeof input === 'object' && !Array.isArray(input)) {
      if (input.constraints !== undefined && input.constraints !== null) {
        return normalizeConstraints(input.constraints, undefined, n);
      }
      var matrix = firstDefined([
        input.A, input.a, input.matrix, input.coefficients, input.coeffs,
        input.weights, input.rows, input.lhs
      ]);
      var values = firstDefined([
        input.b, input.values, input.rhs, input.value, input.targets,
        input.target
      ]);
      if (matrix === undefined) {
        throw new TypeError('Constraints must provide a coefficient matrix (A)');
      }
      return normalizeConstraints(matrix, values, n);
    }

    if (!Array.isArray(input)) {
      throw new TypeError('Constraints must be an object or an array');
    }
    if (input.length === 0) {
      if (rhs !== null && rhs !== undefined &&
          (Array.isArray(rhs) ? rhs.length > 0 : true)) {
        throw new TypeError('Constraint values were given without any coefficients');
      }
      return { A: [], b: [] };
    }

    var A = [];
    var b = [];
    var first = input[0];

    // A two-element pair [matrix, values]: the second element is a flat value
    // vector (whereas a matrix with appended values has every row as an array
    // of numbers one longer than the coefficient count).
    if (rhs === null || rhs === undefined) {
      if (input.length === 2 &&
          Array.isArray(input[0]) && input[0].length > 0 &&
          Array.isArray(input[1]) && input[1].length > 0 &&
          !Array.isArray(input[1][0])) {
        var matrixIsRows = Array.isArray(input[0][0]) &&
          input[0].length === input[1].length;
        var matrixIsSingleRow = !Array.isArray(input[0][0]) &&
          input[0].length === n && input[1].length === 1;
        if (matrixIsRows || matrixIsSingleRow) {
          return parseConstraints(input[0], input[1], n);
        }
      }
    }

    if (Array.isArray(first)) {
      if (rhs !== null && rhs !== undefined) {
        var rhsValues = Array.isArray(rhs) ? rhs : [rhs];
        if (rhsValues.length !== input.length) {
          throw new TypeError('Number of constraint values does not match the number of rows');
        }
        for (var i = 0; i < input.length; i++) {
          A.push(checkRow(input[i], n, i));
          b.push(rhsValues[i]);
        }
      } else {
        for (i = 0; i < input.length; i++) {
          var row = input[i];
          if (!Array.isArray(row) || row.length !== n + 1) {
            throw new TypeError('Constraint row ' + i + ' must contain ' + n +
              ' coefficients followed by its value');
          }
          A.push(checkRow(row.slice(0, n), n, i));
          b.push(row[n]);
        }
      }
    } else if (typeof first === 'object' && first !== null) {
      for (i = 0; i < input.length; i++) {
        var entry = input[i];
        var entryRow = firstDefined([
          entry.A, entry.a, entry.coefficients, entry.coeffs, entry.weights,
          entry.row, entry.vector
        ]);
        var entryValue = firstDefined([
          entry.b, entry.value, entry.rhs, entry.target, entry.result
        ]);
        if (!Array.isArray(entryRow)) {
          throw new TypeError('Constraint ' + i + ' must provide a coefficient array');
        }
        A.push(checkRow(entryRow, n, i));
        b.push(entryValue);
      }
    } else if (typeof first === 'number') {
      A.push(checkRow(input, n, 0));
      b.push(Array.isArray(rhs) ? rhs[0] : rhs);
    } else {
      throw new TypeError('Unsupported constraint shape');
    }

    for (i = 0; i < b.length; i++) {
      if (!isFiniteNumber(b[i])) {
        throw new TypeError('Constraint value ' + i + ' must be a finite number');
      }
    }
    return { A: A, b: b };
  }

  // ---------------------------------------------------------------------
  // Distributions
  // ---------------------------------------------------------------------

  function MultivariateGaussian(mean, covariance) {
    checkFiniteVector(mean, 'mean');
    var n = mean.length;
    if (n === 0) {
      throw new Error('A joint Gaussian needs at least one component');
    }
    if (!Array.isArray(covariance) || covariance.length !== n) {
      throw new TypeError('covariance must be a ' + n + ' x ' + n + ' matrix');
    }
    for (var i = 0; i < n; i++) {
      checkFiniteVector(covariance[i], 'covariance[' + i + ']');
      if (covariance[i].length !== n) {
        throw new TypeError('covariance must be a ' + n + ' x ' + n + ' matrix');
      }
    }

    var sigma = symmetrise(covariance, n);
    var eigen = symmetricEigen(sigma);
    var maxValue = Math.max(0, eigen.values[0]);
    if (!(maxValue > 0)) {
      throw new Error('Covariance matrix must be positive definite');
    }
    for (i = 0; i < n; i++) {
      if (eigen.values[i] < -1e-8 * maxValue) {
        throw new Error('Covariance matrix must be positive semidefinite');
      }
    }

    this.mean = mean.slice();
    this.means = this.mean;
    this.covariance = sigma;
    this.dimension = n;
    this._eigen = eigen;
  }

  /**
   * Returns the conditional distribution N(mu_c, Sigma_c) for A x = b.
   */
  MultivariateGaussian.prototype.conditional = function(constraints, rhs) {
    return new ConditionalGaussian(this, normalizeConstraints(constraints, rhs, this.dimension));
  };

  /**
   * Samples `count` vectors, optionally conditioned on A x = b.
   *
   * Accepted calls:
   *   random(count)
   *   random(count, randFn)
   *   random(count, constraints)              constraints in any accepted shape
   *   random(count, constraints, randFn)
   *   random(count, A, b[, randFn])
   *   random({count, constraints, randFn})
   */
  MultivariateGaussian.prototype.random = function(count, constraints, randFn) {
    var options = parseSampleArguments(arguments);
    var sampler = options.constraints
      ? this.conditional(options.constraints)
      : new ConditionalGaussian(this, { A: [], b: [] });
    return sampler.random(options.count, options.randFn);
  };

  MultivariateGaussian.prototype.sample = function() {
    return this.random.apply(this, arguments);
  };

  MultivariateGaussian.prototype.constrainedRandom = function() {
    return this.random.apply(this, arguments);
  };

  MultivariateGaussian.prototype.randomConstrained = function() {
    return this.random.apply(this, arguments);
  };

  /**
   * Parses the flexible sampling-call shapes shared by both distributions.
   */
  function parseSampleArguments(args) {
    var first = args[0];
    var rest = Array.prototype.slice.call(args, 1);
    var count;
    var constraints;
    var randFn;
    var second = rest[0];
    var third = rest[1];

    if (first !== null && typeof first === 'object' && !Array.isArray(first)) {
      count = first.count !== undefined ? first.count
        : (first.size !== undefined ? first.size : first.num);
      constraints = firstDefined([
        first.constraints, first.constraint, first.A, first.a
      ]);
      if (constraints !== undefined && first.A !== undefined && first.b !== undefined &&
          first.constraints === undefined && first.constraint === undefined) {
        constraints = { A: first.A, b: first.b };
      }
      randFn = firstDefined([first.randFn, first.random, first.rng]);
      return { count: count, constraints: constraints, randFn: randFn };
    }

    count = first;
    var extra = [];
    for (var i = 0; i < rest.length; i++) {
      var argument = rest[i];
      if (argument === null || argument === undefined) { continue; }
      if (typeof argument === 'function') {
        randFn = argument;
      } else {
        extra.push(argument);
      }
    }

    if (extra.length === 2 && Array.isArray(extra[0]) && Array.isArray(extra[1])) {
      // (count, A, b): a coefficient matrix followed by a value vector.
      constraints = { A: extra[0], b: extra[1] };
    } else if (extra.length === 1) {
      constraints = extra[0];
    } else if (extra.length > 1) {
      // A flat coefficient vector plus its scalar value.
      if (extra.length === 2 && Array.isArray(extra[0]) && isFiniteNumber(extra[1])) {
        constraints = { A: extra[0], b: [extra[1]] };
      } else {
        throw new TypeError('Unsupported sampling arguments');
      }
    }
    return { count: count, constraints: constraints, randFn: randFn };
  }

  function ConditionalGaussian(model, constraints) {
    var n = model.dimension;
    var A = constraints.A;
    var b = constraints.b;

    var mean = model.mean.slice();
    var sigmaEigen = model._eigen;

    // Factor Sigma = W W^T from its eigen decomposition, dropping directions
    // whose variance is exactly zero (this also covers singular covariance).
    // Tiny positive variances are kept so that a constraint may still rely on
    // them; only rounding noise below zero is clamped to zero.
    var whiteColumns = [];
    for (var j = 0; j < n; j++) {
      var sigmaValue = sigmaEigen.values[j];
      if (!(sigmaValue > 0)) { continue; }
      var root = Math.sqrt(sigmaValue);
      var column = new Array(n);
      for (var i = 0; i < n; i++) { column[i] = sigmaEigen.vectors[i][j] * root; }
      whiteColumns.push(column);
    }
    var k = whiteColumns.length;
    var factorColumns = whiteColumns;
    var projection = null;

    if (A.length > 0) {
      // Work in whitened coordinates z with x = mu + W z.  Constraints become
      // C z = beta, C = A W, beta = b - A mu.
      var C = zeros(A.length, k);
      for (i = 0; i < A.length; i++) {
        for (j = 0; j < k; j++) {
          var cValue = 0;
          for (var l = 0; l < n; l++) { cValue += A[i][l] * whiteColumns[j][l]; }
          C[i][j] = cValue;
        }
      }

      var CCt = zeros(A.length, A.length);
      for (i = 0; i < A.length; i++) {
        for (j = 0; j < A.length; j++) { CCt[i][j] = dot(C[i], C[j]); }
      }
      var beta = new Array(A.length);
      for (i = 0; i < A.length; i++) { beta[i] = b[i] - dot(A[i], model.mean); }

      var solved = pseudoSolve(symmetricEigen(CCt), beta, ZERO_SINGULAR_VALUE);

      var scale = 1;
      var candidates = [infinityNorm(beta), infinityNorm(b)];
      for (i = 0; i < candidates.length; i++) {
        if (candidates[i] > scale) { scale = candidates[i]; }
      }
      if (infinityNorm(solved.residual) > 1e-8 * scale) {
        throw new Error('Linear constraints are incompatible: no x satisfies A x = b');
      }

      // mu_c = mu + W C^T lambda.
      var ctLambda = new Array(k).fill(0);
      for (j = 0; j < k; j++) {
        var sum = 0;
        for (i = 0; i < A.length; i++) { sum += C[i][j] * solved.solution[i]; }
        ctLambda[j] = sum;
      }
      for (i = 0; i < n; i++) {
        var shift = 0;
        for (j = 0; j < k; j++) { shift += whiteColumns[j][i] * ctLambda[j]; }
        mean[i] += shift;
      }

      // Conditional factor: W restricted to the null space of C, i.e.
      // Sigma_c = W (I - P_C) W^T = (W Q)(W Q)^T with Q the null space basis.
      var CtC = zeros(k, k);
      for (i = 0; i < k; i++) {
        for (j = i; j < k; j++) {
          var entry = 0;
          for (var r = 0; r < A.length; r++) { entry += C[r][i] * C[r][j]; }
          CtC[i][j] = entry;
          CtC[j][i] = entry;
        }
      }
      var ctEigen = symmetricEigen(CtC);
      var maxCtC = Math.max(0, ctEigen.values[0]);
      var nullThreshold = maxCtC > 0 ? ZERO_SINGULAR_VALUE * maxCtC : Number.MAX_VALUE;
      var nullColumns = [];
      for (j = 0; j < k; j++) {
        if (ctEigen.values[j] > nullThreshold) { continue; }
        var q = eigenColumn(ctEigen, j);
        var nullColumn = new Array(n);
        for (i = 0; i < n; i++) {
          var wq = 0;
          for (l = 0; l < k; l++) { wq += whiteColumns[l][i] * q[l]; }
          nullColumn[i] = wq;
        }
        nullColumns.push(nullColumn);
      }
      factorColumns = nullColumns;

      // Orthogonal projection onto {x: A x = b}, used to clear the last
      // rounding error: x <- x - A^T (A A^T)^+ (A x - b).
      var AAt = zeros(A.length, A.length);
      for (i = 0; i < A.length; i++) {
        for (j = 0; j < A.length; j++) { AAt[i][j] = dot(A[i], A[j]); }
      }
      var aatEigen = symmetricEigen(AAt);
      var maxAAt = Math.max(0, aatEigen.values[0]);
      var aatThreshold = maxAAt > 0 ? ZERO_SINGULAR_VALUE * maxAAt : 0;
      var projectionMatrix = zeros(n, A.length);
      for (j = 0; j < A.length; j++) {
        if (aatEigen.values[j] <= aatThreshold) { continue; }
        var u = eigenColumn(aatEigen, j);
        for (i = 0; i < n; i++) {
          var atU = 0;
          for (l = 0; l < A.length; l++) { atU += A[l][i] * u[l]; }
          for (l = 0; l < A.length; l++) {
            projectionMatrix[i][l] += atU * u[l] / aatEigen.values[j];
          }
        }
      }
      projection = { A: A, b: b, matrix: projectionMatrix };
    }

    var covariance = zeros(n, n);
    for (i = 0; i < n; i++) {
      for (j = 0; j < n; j++) {
        var entry = 0;
        for (var f = 0; f < factorColumns.length; f++) {
          entry += factorColumns[f][i] * factorColumns[f][j];
        }
        covariance[i][j] = entry;
      }
    }

    this.mean = mean;
    this.means = mean;
    this.covariance = covariance;
    this.dimension = n;
    this.factor = factorColumns;
    this.constraints = { A: A, b: b };
    this._projection = projection;
  }

  /**
   * Samples `count` vectors from this (conditional) distribution.
   */
  ConditionalGaussian.prototype.random = function(count, randFn) {
    if (count !== null && typeof count === 'object' && !Array.isArray(count)) {
      randFn = firstDefined([count.randFn, count.random, count.rng]);
      count = count.count !== undefined ? count.count
        : (count.size !== undefined ? count.size : count.num);
    }
    count = Number(count);
    if (!(count >= 0)) {
      throw new TypeError('Number of samples must be a non-negative number');
    }
    count = Math.floor(count);
    if (randFn !== undefined && randFn !== null && typeof randFn !== 'function') {
      throw new TypeError('randFn must be a function');
    }

    var source = createNormalSource(randFn || Math.random);
    var mean = this.mean;
    var factor = this.factor;
    var n = this.dimension;
    var projection = this._projection;
    var output = new Array(count);

    for (var s = 0; s < count; s++) {
      var x = mean.slice();
      for (var f = 0; f < factor.length; f++) {
        var z = source();
        var column = factor[f];
        for (var i = 0; i < n; i++) { x[i] += column[i] * z; }
      }
      if (projection !== null) {
        var A = projection.A;
        var rhs = projection.b;
        var pMatrix = projection.matrix;
        // A couple of projection passes drive the residual down to the level
        // of the rounding error in the dot products themselves.  The residual
        // is accumulated with compensation so the loop stops on the true
        // value instead of on a noisy one.
        for (var pass = 0; pass < 3; pass++) {
          var worst = 0;
          var residual = new Array(A.length);
          for (var r = 0; r < A.length; r++) {
            residual[r] = compensatedResidual(A[r], x, rhs[r]);
            if (Math.abs(residual[r]) > worst) { worst = Math.abs(residual[r]); }
          }
          if (worst === 0) { break; }
          for (i = 0; i < n; i++) {
            var delta = 0;
            for (r = 0; r < A.length; r++) { delta += pMatrix[i][r] * residual[r]; }
            x[i] -= delta;
          }
        }
      }
      for (i = 0; i < n; i++) {
        if (!isFinite(x[i])) {
          throw new Error('Random source produced a non-finite sample');
        }
      }
      output[s] = x;
    }
    return output;
  };

  ConditionalGaussian.prototype.sample = function(count, randFn) {
    return this.random(count, randFn);
  };

  ConditionalGaussian.prototype.constrainedRandom = function(count, randFn) {
    return this.random(count, randFn);
  };

  // ---------------------------------------------------------------------
  // Factories
  // ---------------------------------------------------------------------

  function isDistribution(value) {
    return value !== null && typeof value === 'object' &&
      isFiniteNumber(value.mean) && isFiniteNumber(value.variance);
  }

  /**
   * A joint Gaussian with independent components.  Accepts either matched
   * means/variances arrays or an array of distribution-like objects.
   */
  function joint(means, variances) {
    var meanValues;
    var varianceValues;
    if (Array.isArray(means) && means.length > 0 && isDistribution(means[0])) {
      checkFiniteVector(means.map(function(d) { return d.mean; }), 'means');
      meanValues = means.map(function(d) { return d.mean; });
      varianceValues = means.map(function(d) { return d.variance; });
    } else {
      meanValues = means;
      varianceValues = variances;
    }

    checkFiniteVector(meanValues, 'means');
    var n = meanValues.length;
    if (!Array.isArray(varianceValues)) {
      if (isFiniteNumber(varianceValues)) {
        varianceValues = new Array(n).fill(varianceValues);
      } else {
        throw new TypeError('variances must be an array of positive numbers');
      }
    }
    checkFiniteVector(varianceValues, 'variances');
    if (varianceValues.length !== n) {
      throw new TypeError('means and variances must have the same length');
    }

    var covariance = zeros(n, n);
    for (var i = 0; i < n; i++) {
      if (!(varianceValues[i] > 0)) {
        throw new Error('Variance must be > 0 (but was ' + varianceValues[i] + ')');
      }
      covariance[i][i] = varianceValues[i];
    }
    return new MultivariateGaussian(meanValues, covariance);
  }

  function multivariate(mean, covariance) {
    return new MultivariateGaussian(mean, covariance);
  }

  /**
   * Samples from a joint Gaussian of independent components, optionally
   * conditioned on constraints.  Arguments after the component specifiers may
   * be, in any order, the sample count, the constraints and a random source.
   */
  function jointRandom(means, variances) {
    var distributions;
    var rest;
    if (Array.isArray(means) && means.length > 0 && isDistribution(means[0])) {
      distributions = joint(means);
      rest = Array.prototype.slice.call(arguments, 1);
    } else {
      distributions = joint(means, variances);
      rest = Array.prototype.slice.call(arguments, 2);
    }

    var count = null;
    var constraints;
    var randFn;
    for (var i = 0; i < rest.length; i++) {
      var argument = rest[i];
      if (argument === null || argument === undefined) { continue; }
      if (typeof argument === 'function') {
        randFn = argument;
      } else if (isFiniteNumber(argument)) {
        count = argument;
      } else if (constraints === undefined) {
        constraints = argument;
      }
    }

    if (count === null) {
      var conditional = constraints !== undefined
        ? distributions.conditional(constraints)
        : distributions;
      return conditional;
    }
    return distributions.random(count, constraints, randFn);
  }

  function conditional(means, variances) {
    if (Array.isArray(means) && means.length > 0 && isDistribution(means[0])) {
      return joint(means).conditional(variances);
    }
    var rest = Array.prototype.slice.call(arguments, 2);
    return joint(means, variances).conditional(rest[0], rest[1]);
  }

  exports({
    MultivariateGaussian: MultivariateGaussian,
    ConditionalGaussian: ConditionalGaussian,
    multivariate: multivariate,
    joint: joint,
    jointRandom: jointRandom,
    conditional: conditional,
    normalizeConstraints: normalizeConstraints,
    symmetricEigen: symmetricEigen
  });

})
(typeof(exports) !== "undefined"
    ? function(e) { module.exports = e; }
    // istanbul ignore next
    : function(e) { this["gaussianConstrained"] = e; });
