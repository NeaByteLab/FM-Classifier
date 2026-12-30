import Guard from '@app/internals/guard.ts'
import Numeric from '@app/internals/numeric.ts'

/**
 * Media feature helpers.
 * @description Extracts image and audio feature vectors.
 */
export default (() => {
  /** Internal module state */
  const state = {
    audio: {
      args: '-v error -i pipe:0 -t 2 -ar 8000 -ac 1 -f f32le pipe:1',
      bands: 16,
      window: Array.from(
        { length: 512 },
        (_, index) => 0.5 - 0.5 * Math.cos((2 * Math.PI * index) / 511)
      )
    },
    cache: new Map<string, number[]>(),
    command: 'ffmpeg',
    image: {
      args: '-v error -i pipe:0 -vf scale=8:8 -frames:v 1 -f rawvideo -pix_fmt rgb24 pipe:1',
      bins: 8,
      grid: 8
    },
    pattern: /^data:(image|audio)\/[a-z0-9.+-]+;base64,([a-z0-9+/=\s]+)$/i
  }

  /**
   * Extract audio features.
   * @description Computes spectral bands and loudness features.
   * @param samples - Decoded mono audio samples
   * @returns Normalized audio feature vector
   * @throws {RangeError} When audio has no samples
   * @example
   * ```ts
   * audio(Float32Array.from([0, 1]))
   * // returns feature vector
   * ```
   */
  function audio(samples: Float32Array): number[] {
    if (!(samples.length > 0)) {
      throw new RangeError('Audio data contains no samples after decoding')
    }
    const size = state.audio.window.length
    const spectrum = new Float64Array(size / 2 + 1)
    const frames = Math.min(64, Math.max(1, Math.ceil(samples.length / size)))
    for (let frame = 0; frame < frames; frame += 1) {
      const values = Array.from({ length: size }, (_, index) => {
        const source = frame * size + index
        return source < samples.length ? samples[source]! * state.audio.window[index]! : 0
      })
      const transformed = Numeric.fft(values)
      transformed[0].forEach((value, index) => {
        spectrum[index] = spectrum[index]! + value ** 2 + transformed[1][index]! ** 2
      })
    }
    const maximum = size / 2
    const bands = Numeric.normalize(
      Array.from({ length: state.audio.bands }, (_, band) => {
        const start = Math.floor(maximum ** (band / state.audio.bands))
        const end = Math.max(start + 1, Math.floor(maximum ** ((band + 1) / state.audio.bands)))
        return Math.log1p(
          spectrum.subarray(start, end).reduce((sum, value) => sum + value / frames, 0)
        )
      })
    )
    const segmentSize = Math.max(1, Math.floor(samples.length / 4))
    bands.push(...Array.from({ length: 4 }, (_, segment) => {
      const start = segment * segmentSize
      const slice = samples.subarray(
        start,
        segment === 3 ? samples.length : Math.min(samples.length, start + segmentSize)
      )
      return slice.length > 0
        ? Math.sqrt(slice.reduce((sum, value) => sum + value ** 2, 0) / slice.length)
        : 0
    }))
    return scale(bands)
  }

  /**
   * Decode media with backend tools.
   * @description Decodes data URI then extracts features.
   * @param kind - Media kind image or audio
   * @param value - Base64 media data URI
   * @returns Extracted feature vector
   * @throws {TypeError} When media data URI is invalid
   * @throws {RangeError} When media decoding fails
   * @example
   * ```ts
   * back('image', imageUri)
   * // returns image feature vector
   * ```
   */
  function back(kind: 'image' | 'audio', value: unknown): number[] {
    if (kind === 'image') {
      return image(run(value, 'image', state.image.args, 65536))
    }
    const raw = run(value, 'audio', state.audio.args, 8388608)
    const count = Math.floor(raw.length / 4)
    if (!(count > 0)) {
      throw new RangeError('Decoded audio contains no 32-bit float samples')
    }
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
    return audio(
      Float32Array.from({ length: count }, (_, index) => view.getFloat32(index * 4, true))
    )
  }

  /**
   * Decode media in browser.
   * @description Uses browser APIs to extract features.
   * @param kind - Media kind image or audio
   * @param value - Base64 media data URI
   * @returns Promise resolving to feature vector
   * @throws {TypeError} When media data URI is invalid
   * @throws {RangeError} When media decoding fails
   * @example
   * ```ts
   * await browser('image', imageUri)
   * // returns image feature vector
   * ```
   */
  async function browser(kind: 'image' | 'audio', value: unknown): Promise<number[]> {
    if (kind === 'image') {
      const bitmap = await createImageBitmap(new Blob([buffer(value, 'image')]))
      const element = typeof OffscreenCanvas === 'function'
        ? new OffscreenCanvas(state.image.grid, state.image.grid)
        : document.createElement('canvas')
      element.width = state.image.grid
      element.height = state.image.grid
      const context = element.getContext('2d')
      if (!(context !== null)) {
        throw new TypeError('Canvas 2D context is unavailable in this browser environment')
      }
      const drawing = context as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D
      drawing.drawImage(bitmap, 0, 0, state.image.grid, state.image.grid)
      const data = drawing.getImageData(0, 0, state.image.grid, state.image.grid).data
      bitmap.close()
      return image(data.filter((_, index) => index % 4 !== 3))
    }
    const context = new OfflineAudioContext(1, 16000, 8000)
    const bytes = buffer(value, 'audio')
    const decoded = await context.decodeAudioData(
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer
    )
    return audio(decoded.getChannelData(0).slice(0, 16000))
  }

  /**
   * Decode base64 media buffer.
   * @description Validates data URI and decodes bytes.
   * @param value - Base64 media data URI
   * @param kind - Expected media kind
   * @returns Decoded binary bytes
   * @throws {TypeError} When type, MIME, or base64 is invalid
   * @example
   * ```ts
   * buffer('data:image/png;base64,AA==', 'image')
   * // returns byte array
   * ```
   */
  function buffer(value: unknown, kind: string): Uint8Array<ArrayBuffer> {
    if (!(typeof value === 'string')) {
      throw new TypeError(
        `Media sample for ${kind} must be a base64 data URI string, received ${Guard.brief(value)}`
      )
    }
    const match = state.pattern.exec(value as string)
    if (!(match !== null)) {
      throw new TypeError(
        `Media sample for ${kind} must be a base64 data URI, received ${Guard.brief(value)}`
      )
    }
    if (!(match![1]!.toLowerCase() === kind)) {
      throw new TypeError(
        `Media sample for ${kind} must use a ${kind} MIME type, received ${
          match![1]!.toLowerCase()
        }`
      )
    }
    try {
      return Uint8Array.from(
        atob(match![2]!.replace(/\s+/g, '')),
        (character) => character.charCodeAt(0)
      )
    } catch {
      throw new TypeError(
        `Media sample for ${kind} must contain valid base64 data after the data URI prefix`
      )
    }
  }

  /**
   * Extract image features.
   * @description Builds normalized color histogram features.
   * @param raw - Decoded RGB pixel bytes
   * @returns Normalized image feature vector
   * @throws {RangeError} When pixel bytes are too short
   * @example
   * ```ts
   * image(new Uint8Array(192))
   * // returns feature vector
   * ```
   */
  function image(raw: Uint8Array | Uint8ClampedArray): number[] {
    const grid = state.image.grid
    const bytes = grid * grid * 3
    if (!(raw.length >= bytes)) {
      throw new RangeError(
        `Image sample must decode to at least ${bytes} RGB bytes for ${grid}x${grid} features, received ${raw.length} bytes`
      )
    }
    const features = Array.from(raw.subarray(0, bytes), (value) => value / 255)
    const histogram = new Array<number>(state.image.bins).fill(0)
    for (let cell = 0; cell < grid * grid; cell += 1) {
      const index = cell * 3
      const value = (features[index]! + features[index + 1]! + features[index + 2]!) / 3
      const bucket = Math.min(state.image.bins - 1, Math.floor(value * state.image.bins))
      histogram[bucket] = histogram[bucket]! + 1
    }
    features.push(...histogram.map((value) => value / (grid * grid)))
    return scale(features)
  }

  /**
   * Recall cached features.
   * @description Returns cached vector when available.
   * @param kind - Media kind string
   * @param value - Media data URI
   * @returns Cached feature vector or undefined
   * @example
   * ```ts
   * recall('image', imageUri)
   * // returns cached vector or undefined
   * ```
   */
  function recall(kind: string, value: unknown): number[] | undefined {
    return state.cache.get(kind + '|' + Numeric.hash(String(value), 0))?.slice()
  }

  /**
   * Run backend media decoder.
   * @description Spawns FFmpeg to decode media bytes.
   * @param value - Base64 media data URI
   * @param kind - Media kind string
   * @param args - FFmpeg argument string
   * @param maxBuffer - Maximum output buffer size
   * @returns Decoded raw output bytes
   * @throws {DOMException} When Node or FFmpeg is unavailable
   * @throws {RangeError} When decoder process fails
   * @example
   * ```ts
   * run(imageUri, 'image', state.image.args, 65536)
   * // returns raw pixel bytes
   * ```
   */
  function run(value: unknown, kind: string, args: string, maxBuffer: number): Uint8Array {
    const bytes = buffer(value, kind)
    const child = (globalThis as {
      process?: { getBuiltinModule?: (name: string) => unknown }
    }).process?.getBuiltinModule?.('child_process') as {
      spawnSync: (
        command: string,
        args: string[],
        options: { input: Uint8Array; maxBuffer: number; windowsHide: boolean }
      ) => { error?: { code?: string }; status: number | null; stdout: Uint8Array }
    } | undefined
    if (child === undefined) {
      throw new DOMException(
        `Synchronous ${kind} decoding requires Node or Deno with child_process support, use predictAsync in the browser or run in Node or Deno`,
        'NotSupportedError'
      )
    }
    const options = { input: bytes, maxBuffer, windowsHide: true }
    const result = child.spawnSync(state.command, args.split(' '), options)
    if (result.error !== undefined) {
      if (result.error.code === 'ENOENT') {
        throw new DOMException(
          `FFmpeg is required to decode ${kind} media but command "${state.command}" was not found on PATH`,
          'NotSupportedError'
        )
      }
      throw new RangeError(
        `Media decoder process for ${kind} using "${state.command}" failed with error code ${
          result.error.code ?? 'unknown'
        }`
      )
    }
    if (!(result.status === 0)) {
      throw new RangeError(
        `Media sample for ${kind} could not be decoded by FFmpeg (exit status ${
          result.status ?? 'unknown'
        })`
      )
    }
    return Uint8Array.from(result.stdout)
  }

  /**
   * Standardize feature values.
   * @description Centers and scales feature vector values.
   * @param features - Raw feature numbers
   * @returns Standardized feature vector
   * @example
   * ```ts
   * scale([1, 2, 3])
   * // returns standardized feature vector
   * ```
   */
  function scale(features: number[]): number[] {
    const average = Numeric.mean(features)
    const deviation = Numeric.std(features)
    return features.map((value) => (value - average) / (deviation || 1))
  }

  /**
   * Store cached features.
   * @description Caches feature vector and returns copy.
   * @param kind - Media kind string
   * @param value - Media data URI
   * @param features - Extracted feature vector
   * @returns Cloned feature vector
   * @example
   * ```ts
   * store('image', imageUri, features)
   * // returns cloned feature vector
   * ```
   */
  function store(kind: string, value: unknown, features: number[]): number[] {
    if (state.cache.size >= 64) {
      state.cache.delete(state.cache.keys().next().value!)
    }
    state.cache.set(kind + '|' + Numeric.hash(String(value), 0), features)
    return features.slice()
  }

  return {
    /**
     * Extract media features synchronously.
     * @description Returns cached or freshly extracted features.
     * @param kind - Media kind image or audio
     * @param value - Base64 media data URI
     * @returns Feature vector
     * @throws {TypeError} When media data URI is invalid
     * @throws {RangeError} When media decoding fails
     * @example
     * ```ts
     * media.features('image', imageUri)
     * // returns feature vector
     * ```
     */
    features(kind: 'image' | 'audio', value: unknown): number[] {
      const cached = recall(kind, value)
      if (cached !== undefined) {
        return cached
      }
      return store(kind, value, back(kind, value))
    },

    /**
     * Extract media features asynchronously.
     * @description Uses browser APIs when document exists.
     * @param kind - Media kind image or audio
     * @param value - Base64 media data URI
     * @returns Promise resolving to feature vector
     * @throws {TypeError} When media data URI is invalid
     * @throws {RangeError} When media decoding fails
     * @example
     * ```ts
     * await media.featuresAsync('image', imageUri)
     * // returns feature vector
     * ```
     */
    async featuresAsync(kind: 'image' | 'audio', value: unknown): Promise<number[]> {
      if (typeof document === 'undefined') {
        return this.features(kind, value)
      }
      const cached = recall(kind, value)
      if (cached !== undefined) {
        return cached
      }
      return store(kind, value, await browser(kind, value))
    }
  }
})()
