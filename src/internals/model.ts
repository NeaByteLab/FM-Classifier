import type * as Types from '@app/types.ts'
import Feature from '@app/internals/feature.ts'
import Guard from '@app/internals/guard.ts'
import Numeric from '@app/internals/numeric.ts'

/**
 * Stored model operations.
 * @description Encodes, decodes, validates, and runs models.
 */
export default (() => {
  /** Internal module state */
  const state = {
    decoder: new TextDecoder(),
    encoder: new TextEncoder(),
    sizes: { image: 201, audio: 21 } as Record<string, number>
  }

  /**
   * Infer predictions from features.
   * @description Scores all targets and returns predictions.
   * @param model - Decoded stored model
   * @param features - Extracted feature vector
   * @returns Prediction object keyed by target
   * @throws {RangeError} When model values are invalid
   * @example
   * ```ts
   * infer(model, [0, 1, 1])
   * // returns prediction object
   * ```
   */
  function infer(model: Types.FmStoredModel, features: number[]): Types.FmPredictions {
    const prediction: Types.FmPredictions = {}
    for (const target of model.targets) {
      const scores = target.weights.map((vector) => Numeric.dot(vector, features))
      if (target.kind === 'class') {
        const probabilities = Numeric.softmax(scores)
        const best = Numeric.argmax(probabilities)
        prediction[target.name] = {
          label: target.labels[best]!,
          confidence: probabilities[best]!,
          probabilities: Object.fromEntries(
            target.labels.map((label, index) => [label, probabilities[index]!])
          )
        }
      } else {
        const values = scores.map((score) => Numeric.sigmoid(score))
        const probabilities = Object.fromEntries(
          target.labels.map((label, index) => [label, values[index]!])
        )
        const labels = target.labels.filter((_, index) => values[index]! >= 0.5)
        prediction[target.name] = {
          labels,
          confidence: labels.length > 0
            ? labels.reduce((sum, label) => sum + probabilities[label]!, 0) / labels.length
            : 0,
          scores: probabilities
        }
      }
    }
    return prediction
  }

  return {
    /**
     * Create model from pattern.
     * @description Validates pattern and returns prediction model.
     * @param pattern - Stored model pattern string
     * @returns Callable prediction model
     * @throws {SyntaxError} When pattern format is invalid
     * @throws {TypeError} When feature or sample type is invalid
     * @throws {RangeError} When model matrices or version is invalid
     * @example
     * ```ts
     * model.create(pattern)
     * // returns loaded model
     * ```
     */
    create(pattern: string): Types.FmModel {
      const model = this.decode(pattern)
      const feature = model.feature
      if (!Guard.record(feature)) {
        throw new TypeError(`Pattern feature must be an object, received ${Guard.brief(feature)}`)
      }
      if (!['table', 'image', 'audio'].includes(feature.kind)) {
        throw new TypeError(
          `Pattern feature kind must be table, image, or audio, received ${
            Guard.brief(feature.kind)
          }`
        )
      }
      if (feature.expand !== undefined && typeof feature.expand !== 'boolean') {
        throw new TypeError(
          `Pattern feature expand must be a boolean, received ${Guard.brief(feature.expand)}`
        )
      }
      if (!Array.isArray(feature.numbers)) {
        throw new TypeError(
          `Pattern feature numbers must be an array, received ${Guard.brief(feature.numbers)}`
        )
      }
      feature.numbers.forEach((slot, index) => {
        if (!Guard.record(slot)) {
          throw new TypeError(
            `Pattern feature numbers[${index}] must be an object, received ${Guard.brief(slot)}`
          )
        }
        if (typeof slot.name !== 'string') {
          throw new TypeError(
            `Pattern feature numbers[${index}].name must be a string, received ${
              Guard.brief(slot.name)
            }`
          )
        }
        if (!Number.isFinite(slot.mean)) {
          throw new TypeError(
            `Pattern feature numbers[${index}].mean must be a finite number, received ${
              Guard.brief(slot.mean)
            }`
          )
        }
        if (!Number.isFinite(slot.std) || slot.std <= 0) {
          throw new TypeError(
            `Pattern feature numbers[${index}].std must be a positive finite number, received ${
              Guard.brief(slot.std)
            }`
          )
        }
      })
      if (
        feature.expand === true &&
        (feature.kind !== 'table' || feature.numbers.length < 2 || feature.numbers.length > 16)
      ) {
        throw new TypeError(
          `Pattern feature expand requires table kind and 2 to 16 numeric features, received ${feature.kind} with ${feature.numbers.length} numbers`
        )
      }
      if (!Array.isArray(feature.strings)) {
        throw new TypeError(
          `Pattern feature strings must be an array, received ${Guard.brief(feature.strings)}`
        )
      }
      feature.strings.forEach((field, index) => {
        if (typeof field !== 'string') {
          throw new TypeError(
            `Pattern feature strings[${index}] must be a string, received ${Guard.brief(field)}`
          )
        }
      })
      if (!Number.isInteger(feature.hashSize) || feature.hashSize < 0) {
        throw new TypeError(
          `Pattern feature hashSize must be a non-negative integer, received ${
            Guard.brief(feature.hashSize)
          }`
        )
      }
      if (!Number.isFinite(feature.salt)) {
        throw new TypeError(
          `Pattern feature salt must be a finite number, received ${Guard.brief(feature.salt)}`
        )
      }
      if (typeof feature.mediaField !== 'string') {
        throw new TypeError(
          `Pattern feature mediaField must be a string, received ${Guard.brief(feature.mediaField)}`
        )
      }
      if (feature.kind !== 'table' && feature.mediaField.length === 0) {
        throw new TypeError(
          `Pattern feature mediaField must be non-empty for ${feature.kind} features`
        )
      }
      if (!Array.isArray(model.targets) || model.targets.length === 0) {
        throw new RangeError(
          `Pattern targets must be a non-empty array, received ${Guard.brief(model.targets)}`
        )
      }
      const count = feature.numbers.length
      const dimension = feature.kind === 'table'
        ? (feature.expand ? count * (count + 3) / 2 : count) + feature.hashSize + 1
        : state.sizes[feature.kind]!
      const names = new Set<string>()
      for (let index = 0; index < model.targets.length; index += 1) {
        const target = model.targets[index]!
        if (!Guard.record(target)) {
          throw new RangeError(
            `Pattern target at index ${index} must be an object, received ${Guard.brief(target)}`
          )
        }
        const name = target.name
        if (typeof name !== 'string' || name.length === 0) {
          throw new RangeError(
            `Pattern target at index ${index} name must be a non-empty string, received ${
              Guard.brief(name)
            }`
          )
        }
        if (names.has(name)) {
          throw new RangeError(`Pattern target name "${name}" is duplicated`)
        }
        if (target.kind !== 'class' && target.kind !== 'labels') {
          throw new RangeError(
            `Pattern target "${name}" kind must be class or labels, received ${
              Guard.brief(target.kind)
            }`
          )
        }
        if (!Array.isArray(target.labels) || target.labels.length === 0) {
          throw new RangeError(
            `Pattern target "${name}" labels must be a non-empty array, received ${
              Guard.brief(target.labels)
            }`
          )
        }
        const seen = new Set<string>()
        target.labels.forEach((label, labelIndex) => {
          if (typeof label !== 'string' || label.length === 0) {
            throw new RangeError(
              `Pattern target "${name}" label at index ${labelIndex} must be a non-empty string, received ${
                Guard.brief(label)
              }`
            )
          }
          if (seen.has(label)) {
            throw new RangeError(`Pattern target "${name}" label "${label}" is duplicated`)
          }
          seen.add(label)
        })
        const weights = target.weights
        if (!Array.isArray(weights) || weights.length !== target.labels.length) {
          throw new RangeError(
            `Pattern target "${name}" weights must have ${target.labels.length} rows, received ${
              Guard.brief(weights)
            }`
          )
        }
        for (let row = 0; row < weights.length; row += 1) {
          const vector = weights[row]
          if (!Array.isArray(vector) || vector.length !== dimension) {
            throw new RangeError(
              `Pattern target "${name}" weights row ${row} must have ${dimension} values, received ${
                Array.isArray(vector) ? vector.length : Guard.brief(vector)
              }`
            )
          }
          const bad = vector.findIndex((entry) => !Number.isFinite(entry))
          if (bad !== -1) {
            throw new RangeError(
              `Pattern target "${name}" weights row ${row} value ${bad} must be a finite number, received ${
                Guard.brief(vector[bad])
              }`
            )
          }
        }
        names.add(name)
      }
      return {
        /**
         * Predict synchronously.
         * @description Extracts features and returns predictions.
         * @param sample - Input sample object
         * @returns Prediction object keyed by target
         * @throws {TypeError} When sample is not an object
         * @throws {RangeError} When media decoding fails
         * @example
         * ```ts
         * model.predict({ age: 21 })
         * // returns prediction object
         * ```
         */
        predict(sample: Record<string, unknown>): Types.FmPredictions {
          if (!(Guard.record(sample))) {
            throw new TypeError(
              `Sample must be an object with ${
                feature.kind === 'table'
                  ? 'tabular fields'
                  : 'a "' + feature.mediaField + '" media field'
              }, received ${Guard.brief(sample)}`
            )
          }
          return infer(model, Feature.vector(feature, sample))
        },
        /**
         * Predict asynchronously.
         * @description Extracts features async then returns predictions.
         * @param sample - Input sample object
         * @returns Promise resolving to prediction object
         * @throws {TypeError} When sample is not an object
         * @throws {RangeError} When media decoding fails
         * @example
         * ```ts
         * await model.predictAsync({ age: 21 })
         * // returns prediction object
         * ```
         */
        async predictAsync(sample: Record<string, unknown>): Promise<Types.FmPredictions> {
          if (!(Guard.record(sample))) {
            throw new TypeError(
              `Sample must be an object with ${
                feature.kind === 'table'
                  ? 'tabular fields'
                  : 'a "' + feature.mediaField + '" media field'
              }, received ${Guard.brief(sample)}`
            )
          }
          return infer(model, await Feature.vectorAsync(feature, sample))
        }
      }
    },

    /**
     * Decode model pattern.
     * @description Parses base64 JSON into stored model.
     * @param pattern - Stored model pattern string
     * @returns Decoded stored model
     * @throws {TypeError} When pattern or payload type is invalid
     * @throws {SyntaxError} When prefix or JSON is invalid
     * @throws {RangeError} When version is unsupported
     * @example
     * ```ts
     * model.decode(pattern)
     * // returns stored model object
     * ```
     */
    decode(pattern: string): Types.FmStoredModel {
      if (!(typeof pattern === 'string')) {
        throw new TypeError(`Pattern must be a string, received ${Guard.brief(pattern)}`)
      }
      if (!(pattern.startsWith('FM1.'))) {
        throw new SyntaxError(`Pattern must start with "FM1.", received ${Guard.brief(pattern)}`)
      }
      let binary = ''
      try {
        binary = atob(pattern.slice(4))
      } catch {
        throw new SyntaxError('Pattern payload must contain valid base64 data after "FM1."')
      }
      let parsed: unknown
      try {
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0))
        parsed = JSON.parse(state.decoder.decode(bytes))
      } catch {
        throw new SyntaxError('Pattern payload must decode to valid UTF-8 JSON')
      }
      if (!(Guard.record(parsed))) {
        throw new TypeError(
          `Pattern payload must decode to a JSON object, received ${Guard.brief(parsed)}`
        )
      }
      const stored = parsed as Types.FmStoredModel
      if (!(stored.version === 1)) {
        throw new RangeError(`Pattern version must be 1, received ${Guard.brief(stored.version)}`)
      }
      return stored
    },

    /**
     * Encode stored model.
     * @description Serializes model into printable pattern string.
     * @param stored - Stored model object
     * @returns Encoded pattern string
     * @example
     * ```ts
     * model.encode(stored)
     * // returns FM1 pattern string
     * ```
     */
    encode(stored: Types.FmStoredModel): string {
      const bytes = state.encoder.encode(JSON.stringify(stored))
      let binary = ''
      for (let offset = 0; offset < bytes.length; offset += 32768) {
        binary += String.fromCharCode(...bytes.subarray(offset, offset + 32768))
      }
      return 'FM1.' + btoa(binary)
    }
  }
})()
