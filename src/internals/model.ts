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
      if (
        !(Guard.record(feature) && ['table', 'image', 'audio'].includes(feature.kind) &&
          typeof feature.expand === 'boolean' && Array.isArray(feature.numbers) &&
          feature.numbers.every((slot) =>
            Guard.record(slot) && typeof slot.name === 'string' &&
            Number.isFinite(slot.mean) && Number.isFinite(slot.std) && slot.std > 0
          ) &&
          !(feature.expand &&
            (feature.kind !== 'table' || feature.numbers.length < 2 ||
              feature.numbers.length > 16)) &&
          Array.isArray(feature.strings) &&
          feature.strings.every((field) => typeof field === 'string') &&
          Number.isInteger(feature.hashSize) && feature.hashSize >= 0 &&
          Number.isFinite(feature.salt) && typeof feature.mediaField === 'string' &&
          (feature.kind === 'table' || feature.mediaField.length > 0))
      ) {
        throw new TypeError('Pattern feature must match the required schema')
      }
      if (!(Array.isArray(model.targets) && model.targets.length > 0)) {
        throw new RangeError('Pattern targets must be a non-empty array')
      }
      const count = feature.numbers.length
      const names = new Set<string>()
      for (let index = 0; index < model.targets.length; index += 1) {
        const target = model.targets[index]!
        if (
          !(Guard.record(target) &&
            typeof target.name === 'string' && target.name.length > 0 &&
            !names.has(target.name) &&
            (target.kind === 'class' || target.kind === 'labels') &&
            Array.isArray(target.labels) && target.labels.length > 0 &&
            target.labels.every((label) => typeof label === 'string' && label.length > 0) &&
            new Set(target.labels).size === target.labels.length &&
            Array.isArray(target.weights) && target.weights.length === target.labels.length &&
            target.weights.every((vector) =>
              Array.isArray(vector) &&
              vector.length === (feature.kind === 'table'
                  ? (feature.expand ? count * (count + 3) / 2 : count) + feature.hashSize + 1
                  : state.sizes[feature.kind]!) &&
              vector.every((entry) => Number.isFinite(entry))
            ))
        ) {
          throw new RangeError(`Pattern target at index ${index} must match the required schema`)
        }
        names.add(target.name)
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
        parsed = JSON.parse(
          state.decoder.decode(
            Uint8Array.from(binary, (character) => character.charCodeAt(0))
          )
        )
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
