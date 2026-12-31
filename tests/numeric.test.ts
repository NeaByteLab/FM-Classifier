import * as Assert from '@std/assert'
import Numeric from '@app/internals/numeric.ts'

function close(actual: number[], expected: number[], tolerance = 1e-9): void {
  Assert.assertEquals(actual.length, expected.length)
  for (let index = 0; index < actual.length; index += 1) {
    Assert.assertEquals(Math.abs(actual[index]! - expected[index]!) <= tolerance, true)
  }
}

Deno.test('numeric fft and gradient helpers', () => {
  Assert.assertThrows(() => Numeric.fft([]), RangeError)
  Assert.assertThrows(() => Numeric.fft([1, 2, 3]), RangeError)
  Assert.assertEquals(Numeric.fft([5]), [[5], [0]])
  const pair = Numeric.fft([1, 2])
  close(pair[0], [3, -1])
  close(pair[1], [0, 0])
  const value = Numeric.fft([1, 2, 3, 4])
  close(value[0], [10, -2, -2, -2])
  close(value[1], [0, 2, 0, -2])
  const pulse = Numeric.fft([1, 0, 0, 0])
  close(pulse[0], [1, 1, 1, 1])
  close(pulse[1], [0, 0, 0, 0])
  Assert.assertThrows(() => Numeric.gradient([]), RangeError)
  Assert.assertThrows(() => Numeric.gradient([[1, 2], [3]]), RangeError)
  Assert.assertThrows(() => Numeric.gradient([[1, 2, 3]]), RangeError)
  const small = Numeric.gradient([[1, 2], [3, 4]])
  Assert.assertEquals(small[0], [[2, 2], [2, 2]])
  Assert.assertEquals(small[1], [[1, 1], [1, 1]])
  const rectangle = Numeric.gradient([[1, 4, 9], [16, 25, 36]])
  Assert.assertEquals(rectangle[0], [[15, 21, 27], [15, 21, 27]])
  Assert.assertEquals(rectangle[1], [[3, 4, 5], [9, 10, 11]])
})

Deno.test('numeric hash and activation helpers', () => {
  const first = Numeric.hash('hello', 0)
  Assert.assertEquals(first, Numeric.hash('hello', 0))
  Assert.assertEquals(first === Numeric.hash('hello', 1), false)
  Assert.assertEquals(Numeric.hash('', 7), Numeric.hash('', 7))
  Assert.assertEquals(Numeric.hash('東京', 3), Numeric.hash('東京', 3))
  Assert.assertEquals(Numeric.hash('abc', 2147483648) >= 0, true)
  Assert.assertEquals(Numeric.sigmoid(0), 0.5)
  Assert.assertEquals(Numeric.sigmoid(1000), 1)
  Assert.assertEquals(Numeric.sigmoid(-1000), 0)
  Assert.assertThrows(() => Numeric.softmax([]), RangeError)
  Assert.assertEquals(Numeric.softmax([0, 0]), [0.5, 0.5])
  Assert.assertEquals(Numeric.softmax([1000, 1000]), [0.5, 0.5])
  Assert.assertEquals(Numeric.softmax([0]), [1])
  Assert.assertEquals(Numeric.softmax([-1000, 1000]), [0, 1])
  Assert.assertEquals(Numeric.softmax([Infinity, 0]), [1, 0])
  Assert.assertEquals(Numeric.softmax([-Infinity, 0]), [0, 1])
  Assert.assertEquals(Numeric.softmax([NaN, 0]), [0, 1])
  close(Numeric.softmax([1, 2]), [1 / (1 + Math.E), Math.E / (1 + Math.E)])
  Assert.assertEquals(
    Math.abs(Numeric.softmax([1, 2, 3]).reduce((sum, value) => sum + value, 0) - 1) < 1e-12,
    true
  )
})

Deno.test('numeric helpers match numpy reference vectors', () => {
  const transformed = Numeric.fft([1, 0, -1, 2, 0.5, -0.5, 3, 1.5])
  close(
    transformed[0],
    [6.5, 0.5, -0.5, 0.5, 0.5, 0.5, -0.5, 0.5]
  )
  close(
    transformed[1],
    [0, 3.292893218813, 4, -4.707106781187, 0, 4.707106781187, -4, -3.292893218813]
  )
  const matrix = [[1, 4, 9], [16, 25, 36]]
  const gradient = Numeric.gradient(matrix)
  Assert.assertEquals(gradient[0], [[15, 21, 27], [15, 21, 27]])
  Assert.assertEquals(gradient[1], [[3, 4, 5], [9, 10, 11]])
  const solved = Numeric.solve([[3, 1, 0], [1, 4, 1], [0, 1, 5]], [[1, 2], [3, 4], [5, 6]])
  close(solved[0]!, [0.17307692307692304, 0.4615384615384615])
  close(solved[1]!, [0.48076923076923084, 0.6153846153846154])
  close(solved[2]!, [0.9038461538461537, 1.0769230769230769])
})

Deno.test('numeric solve linear system', () => {
  Assert.assertThrows(() => Numeric.solve([], []), RangeError)
  Assert.assertThrows(() => Numeric.solve([[1]], []), RangeError)
  Assert.assertThrows(() => Numeric.solve([[1], [2]], [[1]]), RangeError)
  Assert.assertThrows(() => Numeric.solve([[1, 2]], [[1]]), RangeError)
  Assert.assertThrows(() => Numeric.solve([[0]], [[1]]), RangeError)
  Assert.assertThrows(() => Numeric.solve([[1, 2], [2, 4]], [[1], [2]]), RangeError)
  Assert.assertEquals(Numeric.solve([[2]], [[6]]), [[3]])
  const matrix = [[4, 1, 2], [1, 3, 0], [2, 0, 5]]
  const rhs = [[1, 2], [3, 4], [5, 6]]
  const solution = Numeric.solve(matrix, rhs)
  for (let row = 0; row < 3; row += 1) {
    for (let output = 0; output < 2; output += 1) {
      let total = 0
      for (let column = 0; column < 3; column += 1) {
        total += matrix[row]![column]! * solution[column]![output]!
      }
      Assert.assertEquals(Math.abs(total - rhs[row]![output]!) < 1e-12, true)
    }
  }
})

Deno.test('numeric statistics and dot helpers', () => {
  Assert.assertThrows(() => Numeric.argmax([]), RangeError)
  Assert.assertThrows(() => Numeric.argmin([]), RangeError)
  Assert.assertThrows(() => Numeric.dot([1], [1, 2]), RangeError)
  Assert.assertEquals(Numeric.argmax([1, 3, 3, 2]), 1)
  Assert.assertEquals(Numeric.argmin([5, 2, 2, 9]), 1)
  Assert.assertEquals(Numeric.argmax([1, NaN]), 1)
  Assert.assertEquals(Numeric.argmin([NaN, 1]), 0)
  Assert.assertEquals(Numeric.dot([1, 2, 3], [4, 5, 6]), 32)
  Assert.assertEquals(Numeric.dot([], []), 0)
  Assert.assertEquals(Numeric.mean([]), 0)
  Assert.assertEquals(Numeric.mean([1, 2, 3]), 2)
  Assert.assertEquals(Numeric.std([]), 0)
  Assert.assertEquals(Math.abs(Numeric.std([1, 2, 3]) - Math.sqrt(2 / 3)) < 1e-12, true)
  close(Numeric.normalize([3, 4]), [0.6, 0.8])
  Assert.assertEquals(Numeric.normalize([0, 0]), [0, 0])
  const original = [3, 4]
  Numeric.normalize(original)
  Assert.assertEquals(original, [3, 4])
})
