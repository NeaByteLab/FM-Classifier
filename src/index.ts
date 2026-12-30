import type * as Types from '@app/types.ts'
import * as Internals from '@app/internals/index.ts'

/**
 * Public micro model API.
 * @description Loads and trains ASCII classifier models.
 */
export default (() => {
  return {
    /**
     * Load model from pattern.
     * @description Decodes pattern into a callable model.
     * @param pattern - Stored model pattern string
     * @returns Loaded model instance
     * @throws {TypeError} When pattern is not a string
     * @throws {SyntaxError} When pattern format is invalid
     * @throws {RangeError} When pattern data is invalid
     * @example
     * ```ts
     * const model = api.load(pattern)
     * // returns loaded model
     * ```
     */
    load(pattern: string): Types.FmModel {
      return Internals.Model.create(pattern)
    },

    /**
     * Train model from input.
     * @description Trains classifier and returns pattern string.
     * @param input - Training input payload
     * @returns Promise resolving to pattern string
     * @throws {TypeError} When training input is invalid
     * @throws {RangeError} When training values are invalid
     * @example
     * ```ts
     * await api.train(input)
     * // returns stored pattern string
     * ```
     */
    train(input: Types.FmTrainInput): Promise<string> {
      return Internals.Trainer.run(input)
    }
  }
})() as Types.FmApi

/**
 * Public exported type definitions.
 * @description Re-exports all public types from types module.
 */
export type * from '@app/types.ts'
