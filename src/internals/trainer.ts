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
    defaults: { seed: 0, epochs: 8, hashSize: 128 },
    epochs: (value: number) => Number.isInteger(value) && value >= 0,
    hash: (value: number) => Number.isInteger(value) && value >= 8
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
    const value = input[key] === undefined ? state.defaults[key] : input[key]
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
      if (!(Array.isArray(data) && data.length > 0 && !data.some((row) => !Guard.record(row)))) {
        throw new TypeError(
          `Train data must be a non-empty array of row objects, received ${Guard.brief(data)}`
        )
      }
      const tables = data as Record<string, unknown>[]
      const target = input.target
      const list = typeof target === 'string' ? [target] : target
      if (
        !(Array.isArray(list) && list.length > 0 &&
          list.every((name) => typeof name === 'string' && name.length > 0))
      ) {
        throw new TypeError(
          `Target must be a non-empty string or an array of non-empty strings, received ${
            Guard.brief(target)
          }`
        )
      }
      const names = list as string[]
      const duplicate = names.find((name, index) => names.indexOf(name) !== index)
      if (!(duplicate === undefined)) {
        throw new TypeError(`Target names must be unique, duplicate "${duplicate}"`)
      }
      if (!(input.config === undefined || Guard.record(input.config))) {
        throw new TypeError(`Config must be an object, received ${Guard.brief(input.config)}`)
      }
      const configInput = (input.config ?? {}) as Record<string, unknown>
      const unknown = Object.keys(configInput).find((key) => !(key in state.defaults))
      if (unknown !== undefined) {
        throw new RangeError(`Config ${unknown} is not supported`)
      }
      const config: Types.FmConfig = {
        seed: take(configInput, 'seed', Number.isInteger, 'an integer'),
        epochs: take(configInput, 'epochs', state.epochs, 'a non-negative integer'),
        hashSize: take(configInput, 'hashSize', state.hash, 'an integer of at least 8')
      }
      const feature = Feature.spec(tables, names, config.seed, config.hashSize)
      const matrix = feature.kind === 'table'
        ? tables.map((row) => Feature.vector(feature, row))
        : await Promise.all(tables.map((row) => Feature.vectorAsync(feature, row)))
      if (!(matrix.every((row) => row.every(Number.isFinite)))) {
        throw new RangeError(
          `Feature values must be finite numbers, received ${Guard.brief(matrix)}`
        )
      }
      const dimension = matrix[0]!.length
      const features = dimension - 1
      const mean = new Array<number>(features).fill(0)
      const scale = new Array<number>(features).fill(0)
      for (let index = 0; index < matrix.length; index += 1) {
        for (let column = 0; column < features; column += 1) {
          mean[column] = mean[column]! + matrix[index]![column]!
        }
      }
      for (let column = 0; column < features; column += 1) {
        mean[column] = mean[column]! / matrix.length
      }
      for (let index = 0; index < matrix.length; index += 1) {
        for (let column = 0; column < features; column += 1) {
          const deviation = matrix[index]![column]! - mean[column]!
          scale[column] = scale[column]! + deviation * deviation
        }
      }
      for (let column = 0; column < features; column += 1) {
        const deviation = Math.sqrt(scale[column]! / matrix.length)
        scale[column] = deviation > 1e-8 ? deviation : 1
      }
      const normalized = matrix.map((row) =>
        row.map((value, column) =>
          column < features ? (value - mean[column]!) / scale[column]! : value
        )
      )
      return Model.encode({
        version: 1,
        feature,
        targets: names.map((name) => {
          const kinds = new Set<string>()
          const listRows = tables.map((row, index) => {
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
              return [String(value)]
            }
            if (value.length === 0) {
              kinds.add('empty')
              return []
            }
            kinds.add('list')
            return value.map((label, itemIndex) => {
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
            })
          })
          if (kinds.has('scalar') && kinds.size > 1) {
            throw new TypeError(`Target "${name}" mixes incompatible label types`)
          }
          const kind = kinds.has('list') || kinds.has('empty') ? 'labels' : 'class'
          const labels = [...new Set(listRows.flat())]
          if (!(labels.length > 0)) {
            throw new RangeError(
              `Target "${name}" has no labels after scanning ${tables.length} rows`
            )
          }
          const expected = listRows.map((row) =>
            labels.map((label) =>
              row.includes(label) ? 1 : feature.expand && kind === 'labels' ? -1 : 0
            )
          )
          return {
            name,
            kind,
            labels: labels.slice(),
            weights: (feature.expand
              ? (() => {
                const covariance = zeros(dimension, dimension)
                const correlation = zeros(dimension, labels.length)
                normalized.forEach((values, row) => {
                  const target = expected[row]!
                  const single = kind === 'class' ? target.indexOf(1) : -1
                  for (let left = 0; left < dimension; left += 1) {
                    const value = values[left]!
                    const line = covariance[left]!
                    for (let right = left; right < dimension; right += 1) {
                      line[right] = line[right]! + value * values[right]!
                    }
                    const output = correlation[left]!
                    if (single !== -1) {
                      output[single] = output[single]! + value
                    } else {
                      for (let label = 0; label < labels.length; label += 1) {
                        output[label] = output[label]! + value * target[label]!
                      }
                    }
                  }
                })
                for (let left = 0; left < dimension; left += 1) {
                  covariance[left]![left] = covariance[left]![left]! + 1e-3
                  for (let right = left + 1; right < dimension; right += 1) {
                    covariance[right]![left] = covariance[left]![right]!
                  }
                }
                return ((solved: number[][]) =>
                  Array.from(
                    { length: labels.length },
                    (_, label) =>
                      Array.from({ length: dimension }, (_, column) => solved[column]![label]!)
                  ))(Numeric.solve(covariance, correlation))
              })()
              : (() => {
                const weights = zeros(labels.length, dimension)
                const sums = zeros(labels.length, dimension)
                const stamps = zeros(labels.length, dimension)
                const order = Array.from({ length: normalized.length }, (_, index) => index)
                let random = (config.seed ^ 0x9e3779b9) >>> 0
                if (random === 0) {
                  random = 1
                }
                const scores = new Array<number>(labels.length).fill(0)
                let step = 0
                const advance = (label: number, delta: number, values: number[]): void => {
                  const vector = weights[label]!
                  const total = sums[label]!
                  const stamp = stamps[label]!
                  for (let column = 0; column < dimension; column += 1) {
                    total[column] = total[column]! + vector[column]! * (step - stamp[column]!)
                    vector[column] = vector[column]! + delta * values[column]!
                    stamp[column] = step
                  }
                }
                for (let epoch = 0; epoch < config.epochs; epoch += 1) {
                  for (let left = order.length - 1; left > 0; left -= 1) {
                    random ^= random << 13
                    random ^= random >>> 17
                    random ^= random << 5
                    const right = (random >>> 0) % (left + 1)
                    ;[order[left], order[right]] = [order[right]!, order[left]!]
                  }
                  for (let position = 0; position < order.length; position += 1) {
                    const row = order[position]!
                    const values = normalized[row]!
                    const wanted = expected[row]!
                    step += 1
                    let chosen = 0
                    let peak = -Infinity
                    for (let label = 0; label < labels.length; label += 1) {
                      let score = 0
                      for (let column = 0; column < dimension; column += 1) {
                        score += weights[label]![column]! * values[column]!
                      }
                      scores[label] = score
                      if (score > peak) {
                        peak = score
                        chosen = label
                      }
                    }
                    if (kind === 'class') {
                      const truth = wanted.indexOf(1)
                      if (chosen !== truth) {
                        advance(truth, 1, values)
                        advance(chosen, -1, values)
                      }
                    } else {
                      for (let label = 0; label < labels.length; label += 1) {
                        const direction = wanted[label] === 1 ? 1 : -1
                        if (direction * scores[label]! <= 0) {
                          advance(label, direction, values)
                        }
                      }
                    }
                  }
                }
                for (let label = 0; label < labels.length; label += 1) {
                  const total = sums[label]!
                  for (let column = 0; column < dimension; column += 1) {
                    total[column] = (total[column]! +
                      weights[label]![column]! * (step - stamps[label]![column]!)) /
                      Math.max(step, 1)
                  }
                }
                return sums
              })()).map((vector) => {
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
      })
    }
  }
})()
