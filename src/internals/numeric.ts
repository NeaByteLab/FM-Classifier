/**
 * Numeric math helpers.
 * @description Provides vector, matrix, and FFT operations.
 */
export default (() => {
  /**
   * Estimate line derivatives.
   * @description Computes simple finite difference values.
   * @param line - Numeric line values
   * @returns Derivative array for the line
   * @example
   * ```ts
   * derive([1, 2, 3])
   * // returns [1, 1, 1]
   * ```
   */
  function derive(line: number[]): number[] {
    const last = line.length - 1
    return line.map((_, index) =>
      (line[Math.min(last, index + 1)]! - line[Math.max(0, index - 1)]!) /
      (index === 0 || index === last ? 1 : 2)
    )
  }

  /**
   * Find extreme index.
   * @description Returns argmax or argmin index.
   * @param values - Numeric values to scan
   * @param direction - Selection direction max or min
   * @returns Index of selected extreme value
   * @throws {RangeError} When values array is empty
   * @example
   * ```ts
   * extreme([1, 3, 2], 'max')
   * // returns 1
   * ```
   */
  function extreme(values: number[], direction: 'max' | 'min'): number {
    if (!(values.length > 0)) {
      throw new RangeError(`Cannot compute arg${direction} because the values array is empty`)
    }
    return values.reduce((best, value, index) => {
      if (Number.isNaN(value) && !Number.isNaN(values[best]!)) {
        return index
      }
      return (value - values[best]!) * (direction === 'max' ? 1 : -1) > 0 ? index : best
    }, 0)
  }

  /**
   * Sum numeric values.
   * @description Reduces values by addition.
   * @param values - Numeric values to add
   * @returns Sum of all values
   * @example
   * ```ts
   * total([1, 2, 3])
   * // returns 6
   * ```
   */
  function total(values: number[]): number {
    return values.reduce((sum, value) => sum + value, 0)
  }

  /**
   * Transform complex samples.
   * @description Recursive FFT producing complex arrays.
   * @param real - Real value array
   * @param imaginary - Imaginary value array
   * @returns Transformed real and imaginary arrays
   * @example
   * ```ts
   * transform([1, 0], [0, 0])
   * // returns transformed arrays
   * ```
   */
  function transform(real: number[], imaginary: number[]): [number[], number[]] {
    if (real.length === 1) {
      return [real, imaginary]
    }
    const half = real.length / 2
    const evenReal = new Array<number>(half)
    const evenImaginary = new Array<number>(half)
    const oddReal = new Array<number>(half)
    const oddImaginary = new Array<number>(half)
    for (let index = 0; index < half; index += 1) {
      evenReal[index] = real[index * 2]!
      evenImaginary[index] = imaginary[index * 2]!
      oddReal[index] = real[index * 2 + 1]!
      oddImaginary[index] = imaginary[index * 2 + 1]!
    }
    const even = transform(evenReal, evenImaginary)
    const odd = transform(oddReal, oddImaginary)
    const outputReal = new Array<number>(real.length)
    const outputImaginary = new Array<number>(real.length)
    for (let index = 0; index < half; index += 1) {
      const angle = (-2 * Math.PI * index) / real.length
      const cosine = Math.cos(angle)
      const sine = Math.sin(angle)
      const oddRealPart = odd[0][index]! * cosine - odd[1][index]! * sine
      const oddImaginaryPart = odd[0][index]! * sine + odd[1][index]! * cosine
      outputReal[index] = even[0][index]! + oddRealPart
      outputImaginary[index] = even[1][index]! + oddImaginaryPart
      outputReal[index + half] = even[0][index]! - oddRealPart
      outputImaginary[index + half] = even[1][index]! - oddImaginaryPart
    }
    return [outputReal, outputImaginary]
  }

  return {
    /**
     * Find maximum index.
     * @description Returns index of largest value.
     * @param values - Numeric values to scan
     * @returns Index of maximum value
     * @throws {RangeError} When values array is empty
     * @example
     * ```ts
     * Numeric.argmax([1, 3, 2])
     * // returns 1
     * ```
     */
    argmax(values: number[]): number {
      return extreme(values, 'max')
    },

    /**
     * Find minimum index.
     * @description Returns index of smallest value.
     * @param values - Numeric values to scan
     * @returns Index of minimum value
     * @throws {RangeError} When values array is empty
     * @example
     * ```ts
     * Numeric.argmin([1, 3, 2])
     * // returns 0
     * ```
     */
    argmin(values: number[]): number {
      return extreme(values, 'min')
    },

    /**
     * Compute dot product.
     * @description Multiplies matching vector values and sums.
     * @param left - Left vector values
     * @param right - Right vector values
     * @returns Dot product scalar
     * @throws {RangeError} When vector lengths differ
     * @example
     * ```ts
     * Numeric.dot([1, 2], [3, 4])
     * // returns 11
     * ```
     */
    dot(left: number[], right: number[]): number {
      if (!(left.length === right.length)) {
        throw new RangeError(
          `Dot product requires vectors with the same length, received ${left.length} and ${right.length}`
        )
      }
      let sum = 0
      for (let index = 0; index < left.length; index += 1) {
        sum += left[index]! * right[index]!
      }
      return sum
    },

    /**
     * Compute fast Fourier transform.
     * @description Transforms power of two length values.
     * @param values - Real sample values
     * @returns Real and imaginary output arrays
     * @throws {RangeError} When length is not power of two
     * @example
     * ```ts
     * Numeric.fft([1, 0])
     * // returns transformed arrays
     * ```
     */
    fft(values: number[]): [number[], number[]] {
      const size = values.length
      if (!(size > 0 && (size & (size - 1)) === 0)) {
        throw new RangeError(`FFT length must be a positive power of two, received ${size}`)
      }
      return transform(values.slice(), new Array<number>(size).fill(0))
    },

    /**
     * Compute matrix gradient.
     * @description Returns per axis finite difference matrices.
     * @param values - Rectangular numeric matrix
     * @returns Vertical and horizontal gradient matrices
     * @throws {RangeError} When matrix shape is invalid
     * @example
     * ```ts
     * Numeric.gradient([[1, 2], [3, 4]])
     * // returns gradient matrices
     * ```
     */
    gradient(values: number[][]): [number[][], number[][]] {
      const rows = values.length
      const columns = values[0]?.length ?? 0
      if (!(rows >= 2 && columns >= 2)) {
        throw new RangeError(
          `Gradient matrix must have at least 2 rows and 2 columns, received ${rows} rows and ${columns} columns`
        )
      }
      const ragged = values.findIndex((row) => row.length !== columns)
      if (!(ragged === -1)) {
        throw new RangeError(
          `Gradient matrix must be rectangular, row ${ragged} has length ${
            values[ragged]?.length ?? 0
          } instead of ${columns}`
        )
      }
      return ((vertical: number[][]) => [
        values.map((_, row) => vertical.map((line) => line[row]!)),
        values.map(derive)
      ])(
        Array.from(
          { length: columns },
          (_, column) => derive(values.map((row) => row[column]!))
        )
      )
    },

    /**
     * Hash text value.
     * @description Computes deterministic seeded numeric hash.
     * @param text - Text value to hash
     * @param seed - Numeric hash seed
     * @returns Unsigned hash number
     * @example
     * ```ts
     * Numeric.hash('abc', 0)
     * // returns unsigned hash
     * ```
     */
    hash(text: string, seed: number): number {
      let value = 2166136261
      for (let index = 0; index < text.length; index += 1) {
        value ^= text.charCodeAt(index)
        value = Math.imul(value, 16777619)
      }
      return (value ^ seed) >>> 0
    },

    /**
     * Compute numeric mean.
     * @description Returns average value or zero when empty.
     * @param values - Numeric values to average
     * @returns Mean value
     * @example
     * ```ts
     * Numeric.mean([1, 2, 3])
     * // returns 2
     * ```
     */
    mean(values: number[]): number {
      return values.length === 0 ? 0 : total(values) / values.length
    },

    /**
     * Normalize vector values.
     * @description Scales vector to unit Euclidean length.
     * @param values - Numeric vector values
     * @returns Normalized numeric vector
     * @example
     * ```ts
     * Numeric.normalize([3, 4])
     * // returns [0.6, 0.8]
     * ```
     */
    normalize(values: number[]): number[] {
      const length = Math.sqrt(values.reduce((sum, value) => sum + value ** 2, 0))
      return length === 0 ? values.slice() : values.map((value) => value / length)
    },

    /**
     * Compute sigmoid value.
     * @description Maps number into zero to one range.
     * @param value - Numeric input value
     * @returns Sigmoid transformed value
     * @example
     * ```ts
     * Numeric.sigmoid(0)
     * // returns 0.5
     * ```
     */
    sigmoid(value: number): number {
      return 1 / (1 + Math.exp(-value))
    },

    /**
     * Compute softmax scores.
     * @description Converts scores into normalized probabilities.
     * @param scores - Numeric score values
     * @returns Probability values summing to one
     * @throws {RangeError} When scores array is empty
     * @example
     * ```ts
     * Numeric.softmax([0, 0])
     * // returns [0.5, 0.5]
     * ```
     */
    softmax(scores: number[]): number[] {
      if (!(scores.length > 0)) {
        throw new RangeError('Cannot compute softmax because the scores array is empty')
      }
      const clean = scores.map((score) =>
        Number.isFinite(score) ? score : score > 0 ? Number.MAX_VALUE : -Number.MAX_VALUE
      )
      const exponents = clean.map((score) => Math.exp(score - Math.max(...clean)))
      const probabilities = exponents.map((value) => value / total(exponents))
      const last = probabilities.length - 1
      probabilities[last] = probabilities[last]! + (1 - total(probabilities))
      return probabilities
    },

    /**
     * Solve linear system.
     * @description Solves matrix equation using Gaussian elimination.
     * @param matrix - Square coefficient matrix
     * @param right - Right side value matrix
     * @returns Solved value matrix
     * @throws {RangeError} When dimensions or matrix is invalid
     * @example
     * ```ts
     * Numeric.solve([[2]], [[4]])
     * // returns [[2]]
     * ```
     */
    solve(matrix: number[][], right: number[][]): number[][] {
      const size = matrix.length
      const outputs = right[0]?.length ?? 0
      if (!(size > 0 && outputs > 0 && right.length === size)) {
        throw new RangeError(
          `Linear system dimensions are incompatible, received matrix with ${matrix.length} rows and right side with ${right.length} rows of ${outputs} columns`
        )
      }
      const ragged = matrix.findIndex((row) => row.length !== size)
      if (!(ragged === -1)) {
        throw new RangeError(
          `Linear system matrix must be square, row ${ragged} has length ${
            matrix[ragged]?.length ?? 0
          } instead of ${size}`
        )
      }
      const wrong = right.findIndex((row) => row.length !== outputs)
      if (!(wrong === -1)) {
        throw new RangeError(
          `Linear system right side row ${wrong} must have ${outputs} values, received ${
            right[wrong]?.length ?? 0
          }`
        )
      }
      const rows = matrix.map((row, index) => row.concat(right[index]!))
      for (let column = 0; column < size; column += 1) {
        const pivot = rows.reduce(
          (best, row, index) =>
            index >= column && Math.abs(row[column]!) > Math.abs(rows[best]![column]!)
              ? index
              : best,
          column
        )
        if (!(Math.abs(rows[pivot]![column]!) >= 1e-12)) {
          throw new RangeError(
            `Linear system matrix is singular at column ${column}, pivot magnitude is ${
              Math.abs(rows[pivot]![column]!)
            }`
          )
        }
        ;[rows[column], rows[pivot]] = [rows[pivot]!, rows[column]!]
        const pivotRow = rows[column]!
        for (let row = column + 1; row < size; row += 1) {
          const factor = rows[row]![column]! / pivotRow[column]!
          if (factor !== 0) {
            const line = rows[row]!
            for (let index = column; index < size + outputs; index += 1) {
              line[index] = line[index]! - factor * pivotRow[index]!
            }
          }
        }
      }
      for (let row = size - 1; row >= 0; row -= 1) {
        const line = rows[row]!
        for (let output = 0; output < outputs; output += 1) {
          let value = line[size + output]!
          for (let column = row + 1; column < size; column += 1) {
            value -= line[column]! * rows[column]![size + output]!
          }
          line[size + output] = value / line[row]!
        }
      }
      return rows.map((row) => row.slice(size))
    },

    /**
     * Compute standard deviation.
     * @description Returns population deviation or zero when empty.
     * @param values - Numeric values to measure
     * @returns Standard deviation value
     * @example
     * ```ts
     * Numeric.std([1, 2, 3])
     * // returns 0.816496580927726
     * ```
     */
    std(values: number[]): number {
      if (values.length === 0) {
        return 0
      }
      let sum = 0
      for (let index = 0; index < values.length; index += 1) {
        sum += values[index]!
      }
      let squares = 0
      for (let index = 0; index < values.length; index += 1) {
        squares += (values[index]! - sum / values.length) ** 2
      }
      return Math.sqrt(squares / values.length)
    }
  }
})()
