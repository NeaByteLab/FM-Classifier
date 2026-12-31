import type * as Types from '@app/types.ts'
import Media from '@app/internals/media.ts'
import Numeric from '@app/internals/numeric.ts'

/**
 * Feature extraction helpers.
 * @description Builds feature specs and vectors from rows.
 */
export default (() => {
  return {
    /**
     * Build feature specification.
     * @description Infers feature layout from dataset rows.
     * @param data - Training row objects
     * @param targets - Target field names
     * @param salt - Hash salt value
     * @param hashSize - Number of hash buckets
     * @returns Feature specification object
     * @example
     * ```ts
     * Feature.spec(rows, ['label'], 0, 128)
     * // returns feature specification
     * ```
     */
    spec(
      data: Record<string, unknown>[],
      targets: string[],
      salt: number,
      hashSize: number
    ): Types.FmFeatureSpec {
      const keys = [...new Set(data.flatMap(Object.keys))].filter((key) => !targets.includes(key))
        .sort()
      const media = /^data:(image|audio)\//i
      const mediaField = keys.find((field) =>
        data.every((row) => typeof row[field] === 'string' && media.test(String(row[field])))
      )
      if (mediaField !== undefined) {
        return {
          kind: media.exec(String(data[0]![mediaField]))![1]!
            .toLowerCase() as Types.FmFeatureSpec['kind'],
          numbers: [],
          strings: [],
          hashSize: 0,
          salt,
          mediaField,
          expand: false
        }
      }
      const numbers: Types.FmFeatureSpec['numbers'] = []
      const strings: string[] = []
      for (const field of keys) {
        const column: number[] = []
        let numeric = true
        let sum = 0
        for (let index = 0; index < data.length; index += 1) {
          const value = data[index]![field]
          if (value === null || value === undefined) {
            continue
          }
          if (!(typeof value === 'boolean' || Number.isFinite(value))) {
            numeric = false
            break
          }
          const number = Number(value)
          column.push(number)
          sum += number
        }
        if (numeric && column.length > 0) {
          const average = sum / column.length
          let squares = 0
          for (let index = 0; index < column.length; index += 1) {
            squares += (column[index]! - average) ** 2
          }
          const spread = Math.sqrt(squares / column.length)
          numbers.push({ name: field, mean: average, std: spread > 0 ? spread : 1 })
        } else {
          strings.push(field)
        }
      }
      const count = numbers.length
      return {
        kind: 'table',
        numbers,
        strings,
        hashSize: strings.length > 0 ? hashSize : 0,
        salt,
        mediaField: '',
        expand: count >= 2 && count <= 16 && data.length >= count * (count + 3)
      }
    },

    /**
     * Extract feature vector.
     * @description Converts one sample into numeric vector.
     * @param spec - Feature specification object
     * @param sample - Sample row object
     * @returns Numeric feature vector
     * @throws {TypeError} When media sample is invalid
     * @throws {RangeError} When media decoding fails
     * @example
     * ```ts
     * Feature.vector(spec, { age: 21 })
     * // returns numeric feature vector
     * ```
     */
    vector(spec: Types.FmFeatureSpec, sample: Record<string, unknown>): number[] {
      if (spec.kind !== 'table') {
        const features = Media.features(spec.kind, sample[spec.mediaField])
        features.push(1)
        return features
      }
      const features = spec.numbers.map((slot) => {
        const value = sample[slot.name]
        const numeric = typeof value === 'boolean'
          ? Number(value)
          : typeof value === 'number'
          ? value
          : NaN
        if (!(Number.isFinite(numeric))) {
          return 0
        }
        const normalized = (numeric - slot.mean) / slot.std
        return normalized > 1e150 ? 1e150 : normalized < -1e150 ? -1e150 : normalized
      })
      if (spec.expand) {
        const length = features.length
        for (let left = 0; left < length; left += 1) {
          features.push(features[left]! ** 2)
          for (let right = left + 1; right < length; right += 1) {
            features.push(features[left]! * features[right]!)
          }
        }
      }
      if (spec.hashSize > 0) {
        const hashed = new Array<number>(spec.hashSize).fill(0)
        for (const field of spec.strings) {
          const raw = sample[field]
          if (raw === null || raw === undefined) {
            continue
          }
          const text = (Array.isArray(raw) ? raw.join(' ') : String(raw)).toLowerCase()
          if (text.length > 0) {
            const index = Numeric.hash(field + ':' + text, spec.salt) % spec.hashSize
            hashed[index] = hashed[index]! + 1
          }
          for (let start = 0; start < text.length; start += 1) {
            let value = Numeric.hash(field + ':#', 0)
            for (let offset = 0; offset < 4 && start + offset < text.length; offset += 1) {
              value ^= text.charCodeAt(start + offset)
              value = Math.imul(value, 16777619)
              if (offset >= 2) {
                const index = ((value ^ spec.salt) >>> 0) % spec.hashSize
                hashed[index] = hashed[index]! + 1
              }
            }
          }
        }
        features.push(...Numeric.normalize(hashed.map((value) => Math.log1p(value))))
      }
      features.push(1)
      return features
    },

    /**
     * Extract feature vector asynchronously.
     * @description Converts sample using async media decoding.
     * @param spec - Feature specification object
     * @param row - Sample row object
     * @returns Promise resolving to feature vector
     * @throws {TypeError} When media sample is invalid
     * @throws {RangeError} When media decoding fails
     * @example
     * ```ts
     * await Feature.vectorAsync(spec, row)
     * // returns numeric feature vector
     * ```
     */
    async vectorAsync(spec: Types.FmFeatureSpec, row: Record<string, unknown>): Promise<number[]> {
      if (spec.kind !== 'table') {
        const features = await Media.featuresAsync(spec.kind, row[spec.mediaField])
        features.push(1)
        return features
      }
      return this.vector(spec, row)
    }
  }
})()
