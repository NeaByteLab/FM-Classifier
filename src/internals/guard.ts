/**
 * Guard value helpers.
 * @description Checks values and formats short diagnostics.
 */
export default (() => {
  return {
    /**
     * Format brief value.
     * @description Returns short readable value representation.
     * @param value - Value to format
     * @returns Short textual representation
     * @example
     * ```ts
     * brief('abc')
     * // returns "abc"
     * ```
     */
    brief(value: unknown): string {
      if (typeof value === 'string') {
        const text = value.length > 60 ? value.slice(0, 60) + '...' : value
        return JSON.stringify(text)
      }
      if (typeof value === 'number' || typeof value === 'boolean' || value === undefined) {
        return String(value)
      }
      if (value === null) {
        return 'null'
      }
      if (Array.isArray(value)) {
        return `array(${value.length})`
      }
      return typeof value
    },

    /**
     * Check plain record value.
     * @description Tests whether value is plain object.
     * @param value - Value to inspect
     * @returns True when value is record
     * @example
     * ```ts
     * record({})
     * // returns true
     * ```
     */
    record(value: unknown): value is Record<string, unknown> {
      return typeof value === 'object' && value !== null && !Array.isArray(value)
    }
  }
})()
