import type * as Types from '@app/types.ts'
import Feature from '@app/internals/feature.ts'
import Guard from '@app/internals/guard.ts'
import Model from '@app/internals/model.ts'
import Numeric from '@app/internals/numeric.ts'

/**
 * Model training helpers.
 * @description Trains linear models from feature rows.
 */
export default (() => {
  /** Internal module state */
  const state = {
    defaults: { seed: 0, epochs: 8, learningRate: 2, regularization: 0.01, hashSize: 128 },
    epochs: (value: number) => Number.isInteger(value) && value >= 0,
    hash: (value: number) => Number.isInteger(value) && value >= 8,
    penalty: (value: number) => Number.isFinite(value) && value >= 0,
    rate: (value: number) => Number.isFinite(value) && value > 0
  }

  /**
   * Solve ridge regression weights.
   * @description Computes weights from matrix and targets.
   * @param matrix - Feature matrix rows
   * @param expected - Expected target matrix
   * @param dimension - Feature dimension count
   * @param count - Output target count
   * @returns Weight matrix for all outputs
   * @throws {RangeError} When linear system is invalid
   * @example
   * ```ts
   * ridge([[1, 1]], [[1]], 2, 1)
   * // returns weight matrix
   * ```
   */
  function ridge(rows: number[][], targets: number[][], width: number, count: number): number[][] {
    const covariance = zeros(width, width)
    const correlation = zeros(width, count)
    rows.forEach((values, row) => {
      const target = targets[row]!
      for (let left = 0; left < width; left += 1) {
        const value = values[left]!
        const line = covariance[left]!
        for (let right = left; right < width; right += 1) {
          line[right] = line[right]! + value * values[right]!
        }
        const output = correlation[left]!
        for (let label = 0; label < count; label += 1) {
          output[label] = output[label]! + value * target[label]!
        }
      }
    })
    for (let left = 0; left < width; left += 1) {
      covariance[left]![left] = covariance[left]![left]! + 1e-3
      for (let right = left + 1; right < width; right += 1) {
        covariance[right]![left] = covariance[left]![right]!
      }
    }
    const solved = Numeric.solve(covariance, correlation)
    return Array.from(
      { length: count },
      (_, label) => Array.from({ length: width }, (_, column) => solved[column]![label]!)
    )
  }

  /**
   * Read validated config value.
   * @description Returns default or validated numeric config.
   * @param input - Raw config input object
   * @param key - Config key name
   * @param valid - Value validator function
   * @param hint - Expected value description
   * @returns Validated numeric config value
   * @throws {RangeError} When config value is invalid
   * @example
   * ```ts
   * take({}, 'seed', Number.isInteger, 'an integer')
   * // returns 0
   * ```
   */
  function take(
    input: Record<string, unknown>,
    key: keyof Types.FmConfig,
    valid: (value: number) => boolean,
    hint: string
  ): number {
    const value = input[key] ?? state.defaults[key]
    if (!(typeof value === 'number' && valid(value))) {
      throw new RangeError(`Config ${key} must be ${hint}, received ${Guard.brief(value)}`)
    }
    return value as number
  }

  /**
   * Create zero matrix.
   * @description Allocates rows of zero filled numbers.
   * @param rows - Number of matrix rows
   * @param columns - Number of matrix columns
   * @returns Zero filled numeric matrix
   * @example
   * ```ts
   * zeros(2, 2)
   * // returns [[0, 0], [0, 0]]
   * ```
   */
  function zeros(rows: number, columns: number): number[][] {
    return Array.from({ length: rows }, () => new Array<number>(columns).fill(0))
  }

  return {
    /**
     * Train model from input.
     * @description Validates rows, fits targets, and encodes model.
     * @param input - Training input payload
     * @returns Promise resolving to pattern string
     * @throws {TypeError} When input, rows, targets, or labels are invalid
     * @throws {RangeError} When config or feature values are invalid
     * @example
     * ```ts
     * await Trainer.run({ data: rows, target: 'label' })
     * // returns stored pattern string
     * ```
     */
    async run(input: Types.FmTrainInput): Promise<string> {
      if (!(Guard.record(input))) {
        throw new TypeError(`Train input must be an object, received ${Guard.brief(input)}`)
      }
      const data = input.data
      if (!(Array.isArray(data))) {
        throw new TypeError(
          `Train data must be an array of row objects, received ${Guard.brief(data)}`
        )
      }
      if (!(data.length > 0)) {
        throw new TypeError('Train data must contain at least one row')
      }
      const badRow = data.findIndex((row) => !Guard.record(row))
      if (!(badRow === -1)) {
        throw new TypeError(
          `Train data row ${badRow} must be an object, received ${Guard.brief(data[badRow])}`
        )
      }
      const tables = data as Record<string, unknown>[]
      const target = input.target
      const list = typeof target === 'string' ? [target] : Array.isArray(target) ? target : null
      if (!(list !== null)) {
        throw new TypeError(
          `Target must be a non-empty string or an array of non-empty strings, received ${
            Guard.brief(target)
          }`
        )
      }
      if (!(list!.length > 0)) {
        throw new TypeError('Target array must contain at least one target name')
      }
      list!.forEach((name, index) => {
        if (!(typeof name === 'string' && name.length > 0)) {
          throw new TypeError(
            `Target name at index ${index} must be a non-empty string, received ${
              Guard.brief(name)
            }`
          )
        }
      })
      const names = list as string[]
      const duplicate = names.find((name, index) => names.indexOf(name) !== index)
      if (!(duplicate === undefined)) {
        throw new TypeError(`Target names must be unique, duplicate "${duplicate}"`)
      }
      if (!(input.config === undefined || Guard.record(input.config))) {
        throw new TypeError(`Config must be an object, received ${Guard.brief(input.config)}`)
      }
      const configInput = (input.config ?? {}) as Record<string, unknown>
      const config: Types.FmConfig = {
        seed: take(configInput, 'seed', Number.isInteger, 'an integer'),
        epochs: take(configInput, 'epochs', state.epochs, 'a non-negative integer'),
        learningRate: take(configInput, 'learningRate', state.rate, 'a positive number'),
        regularization: take(configInput, 'regularization', state.penalty, 'a non-negative number'),
        hashSize: take(configInput, 'hashSize', state.hash, 'an integer of at least 8')
      }
      const specs = names.map((name) => {
        const kinds = new Set<string>()
        const listRows: string[][] = []
        tables.forEach((row, index) => {
          const value = row[name]
          if (!(Object.hasOwn(row, name) && value !== null && value !== undefined)) {
            throw new TypeError(`Target "${name}" is missing at row ${index}`)
          }
          if (!Array.isArray(value)) {
            if (!(String(value).length > 0)) {
              throw new TypeError(
                `Label at row ${index} must not be empty, received ${Guard.brief(value)}`
              )
            }
            kinds.add('scalar')
            listRows.push([String(value)])
            return
          }
          const items = value as unknown[]
          if (items.length === 0) {
            kinds.add('empty')
            listRows.push([])
            return
          }
          kinds.add('list')
          listRows.push(items.map((label, itemIndex) => {
            if (
              !(label !== null && label !== undefined && !Guard.record(label) &&
                String(label).length > 0)
            ) {
              throw new TypeError(
                `Label in target "${name}" row ${index} item ${itemIndex} must not be null or undefined or an object, received ${
                  Guard.brief(label)
                }`
              )
            }
            return String(label)
          }))
        })
        const mixed = kinds.has('scalar') && kinds.size > 1
        if (mixed) {
          throw new TypeError(`Target "${name}" mixes incompatible label types`)
        }
        const kind = kinds.has('list') || kinds.has('empty') ? 'labels' : 'class'
        const labels = [...new Set(listRows.flat())]
        if (!(labels.length > 0)) {
          throw new RangeError(
            `Target "${name}" has no labels after scanning ${tables.length} rows`
          )
        }
        return { name, kind, labels, rows: listRows } as const
      })
      const feature = Feature.spec(tables, names, config.seed, config.hashSize)
      const matrix = await Promise.all(tables.map((row) => Feature.vectorAsync(feature, row)))
      if (!(matrix.every((row) => row.every(Number.isFinite)))) {
        throw new RangeError(
          `Feature values must be finite numbers, received ${Guard.brief(matrix)}`
        )
      }
      const samples = matrix.length
      const dimension = matrix[0]!.length
      const rate = config.learningRate
      const penalty = config.regularization
      const mean: number[] = []
      const scale: number[] = []
      for (let column = 0; column < dimension - 1; column += 1) {
        const values = matrix.map((row) => row[column]!)
        mean.push(Numeric.mean(values))
        const deviation = Numeric.std(values)
        scale.push(deviation > 1e-8 ? deviation : 1)
      }
      const normalized = matrix.map((row) =>
        row.map((value, column) =>
          column < dimension - 1 ? (value - mean[column]!) / scale[column]! : value
        )
      )
      const targets = specs.map((spec) => {
        const labels = spec.labels
        const absent = feature.expand && spec.kind === 'labels' ? -1 : 0
        const expected = spec.rows.map((row) =>
          labels.map((label) => (row.includes(label) ? 1 : absent))
        )
        const weights = feature.expand
          ? ridge(normalized, expected, dimension, labels.length)
          : zeros(labels.length, dimension)
        for (let epoch = 0; epoch < (feature.expand ? 0 : config.epochs); epoch += 1) {
          const gradients = zeros(labels.length, dimension)
          normalized.forEach((values, row) => {
            const scores = weights.map((vector) => Numeric.dot(vector, values))
            const probabilities = spec.kind === 'class'
              ? Numeric.softmax(scores)
              : scores.map((score) => Numeric.sigmoid(score))
            probabilities.forEach((probability, label) => {
              const residual = (probability - expected[row]![label]!) / samples
              const gradient = gradients[label]!
              for (let column = 0; column < dimension; column += 1) {
                gradient[column] = gradient[column]! + residual * values[column]!
              }
            })
          })
          weights.forEach((vector, label) => {
            const gradient = gradients[label]!
            for (let column = 0; column < dimension; column += 1) {
              const value = vector[column]!
              vector[column] = value -
                rate * (gradient[column]! + (column < dimension - 1 ? penalty * value : 0))
            }
          })
        }
        return {
          name: spec.name,
          kind: spec.kind,
          labels: labels.slice(),
          weights: weights.map((vector) => {
            const result = vector.map((value, column) =>
              column < dimension - 1 ? value / scale[column]! : value
            )
            result[dimension - 1] = vector[dimension - 1]! -
              vector.slice(0, dimension - 1).reduce(
                (sum, value, column) => sum + value * mean[column]! / scale[column]!,
                0
              )
            return result.map((value) => Number(value.toFixed(8)))
          })
        } as Types.FmTargetModel
      })
      return Model.encode({ version: 1, feature, targets })
    }
  }
})()
