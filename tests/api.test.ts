import type * as Types from '@app/types.ts'
import * as Assert from '@std/assert'
import FM from '@app/index.ts'
import Media from '@app/internals/media.ts'

async function dataUri(path: string, mime: string): Promise<string> {
  const bytes = await Deno.readFile(new URL(path, import.meta.url))
  let binary = ''
  for (let offset = 0; offset < bytes.length; offset += 32768) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 32768))
  }
  return 'data:' + mime + ';base64,' + btoa(binary)
}

function decode(pattern: string): Record<string, unknown> {
  const binary = atob(pattern.slice(4))
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0))
  return JSON.parse(new TextDecoder().decode(bytes)) as Record<string, unknown>
}

const table = [
  { temperature: 70, pressure: 31, result: 'pass' },
  { temperature: 95, pressure: 44, result: 'fail' },
  { temperature: 74, pressure: 33, result: 'pass' },
  { temperature: 91, pressure: 42, result: 'fail' }
]

Deno.test('audio classifier works with wav fixtures', async () => {
  const low = await dataUri('./fixtures/low.wav', 'audio/wav')
  const high = await dataUri('./fixtures/high.wav', 'audio/wav')
  const pattern = await FM.train({
    config: { seed: 0, epochs: 8 },
    data: [
      { audio: low, label: 'low' },
      { audio: high, label: 'high' },
      { audio: low, label: 'low' }
    ],
    target: 'label'
  })
  const model = FM.load(pattern)
  const lowPrediction = model.predict({ audio: low })
  const highPrediction = model.predict({ audio: high })
  Assert.assertEquals(
    (lowPrediction['label'] as Types.FmClassPrediction).label,
    'low'
  )
  Assert.assertEquals(
    (highPrediction['label'] as Types.FmClassPrediction).label,
    'high'
  )
  Assert.assertEquals(await model.predictAsync({ audio: low }), lowPrediction)
})

Deno.test('image classifier works with png fixtures', async () => {
  const data: { image: string; label: string }[] = []
  for (const digit of ['0', '1']) {
    for (let index = 0; index < 4; index += 1) {
      data.push({
        image: await dataUri('./fixtures/mnist/' + digit + '_' + index + '.png', 'image/png'),
        label: digit
      })
    }
  }
  const pattern = await FM.train({ config: { seed: 0, epochs: 8 }, data, target: 'label' })
  const model = FM.load(pattern)
  const zero = await dataUri('./fixtures/mnist/0_4.png', 'image/png')
  const one = await dataUri('./fixtures/mnist/1_4.png', 'image/png')
  Assert.assertEquals(
    (model.predict({ image: zero })['label'] as Types.FmClassPrediction).label,
    '0'
  )
  Assert.assertEquals(
    (model.predict({ image: one })['label'] as Types.FmClassPrediction).label,
    '1'
  )
})

Deno.test('invalid inputs and malformed patterns throw standard errors', async () => {
  Assert.assertThrows(() => FM.load(1 as unknown as string), TypeError)
  Assert.assertThrows(() => FM.load('bad'), SyntaxError)
  Assert.assertThrows(() => FM.load('FM1.' + btoa('not json')), SyntaxError)
  Assert.assertThrows(() => FM.load('FM1.' + btoa('{}')), RangeError)
  await Assert.assertRejects(() => FM.train({ data: [], target: 'label' }), TypeError)
  await Assert.assertRejects(() => FM.train({ data: [{ age: 1 }], target: 'label' }), TypeError)
  await Assert.assertRejects(
    () => FM.train({ config: { epochs: -1 }, data: table, target: 'result' }),
    RangeError
  )
  await Assert.assertRejects(
    () =>
      FM.train({
        data: [{ image: 'data:image/png;base64,AAAA', label: 'x' }],
        target: 'label'
      }),
    RangeError
  )
  await Assert.assertRejects(
    () =>
      FM.train({
        config: { epochs: null as unknown as number },
        data: table,
        target: 'result'
      }),
    RangeError
  )
  await Assert.assertRejects(
    () =>
      FM.train({
        config: { learningRate: 2 } as unknown as Partial<Types.FmConfig>,
        data: table,
        target: 'result'
      }),
    RangeError
  )
  const legacy = decode(await FM.train({ data: table, target: 'result' }))
  delete (legacy['feature'] as Record<string, unknown>)['expand']
  Assert.assertThrows(() => FM.load('FM1.' + btoa(JSON.stringify(legacy))), TypeError)
  const malformedFeature = decode(await FM.train({ data: table, target: 'result' }))
  ;(malformedFeature['feature'] as Record<string, unknown>)['hashSize'] = -1
  Assert.assertThrows(
    () => FM.load('FM1.' + btoa(JSON.stringify(malformedFeature))),
    TypeError
  )
  const malformedTarget = decode(await FM.train({ data: table, target: 'result' }))
  ;(malformedTarget['targets'] as Record<string, unknown>[])[0]!['weights'] = []
  Assert.assertThrows(
    () => FM.load('FM1.' + btoa(JSON.stringify(malformedTarget))),
    RangeError
  )
})

Deno.test('media cache never bypasses sample validation', async () => {
  const zero = await dataUri('./fixtures/mnist/0_0.png', 'image/png')
  const one = await dataUri('./fixtures/mnist/1_0.png', 'image/png')
  const pattern = await FM.train({
    data: [
      { image: zero, label: 'zero' },
      { image: one, label: 'one' }
    ],
    target: 'label'
  })
  const model = FM.load(pattern)
  Assert.assertEquals(
    (model.predict({ image: zero })['label'] as Types.FmClassPrediction).label,
    'zero'
  )
  const fake = { toString: () => zero }
  Assert.assertThrows(() => Media.features('image', fake), TypeError)
})

Deno.test('media field selection is independent of key order', async () => {
  const zero = await dataUri('./fixtures/mnist/0_0.png', 'image/png')
  const one = await dataUri('./fixtures/mnist/1_0.png', 'image/png')
  const pattern = await FM.train({
    data: [
      { z: zero, a: zero, label: 'zero' },
      { a: one, z: one, label: 'one' }
    ],
    target: 'label'
  })
  const stored = decode(pattern)
  const feature = stored['feature'] as Record<string, unknown>
  Assert.assertEquals(feature['mediaField'], 'a')
})

Deno.test('media uri accepts case and whitespace variations', async () => {
  const low = await dataUri('./fixtures/low.wav', 'audio/wav')
  const high = await dataUri('./fixtures/high.wav', 'audio/wav')
  const pattern = await FM.train({
    config: { seed: 0, epochs: 8 },
    data: [
      { audio: low, label: 'low' },
      { audio: high, label: 'high' },
      { audio: low, label: 'low' }
    ],
    target: 'label'
  })
  const upper = low.replace('data:audio/wav;base64,', 'data:AUDIO/WAV;base64,')
  const spaced = high.replace('base64,', 'base64,\n')
  const model = FM.load(pattern)
  Assert.assertEquals(
    (model.predict({ audio: upper })['label'] as Types.FmClassPrediction).label,
    'low'
  )
  Assert.assertEquals(
    (model.predict({ audio: spaced })['label'] as Types.FmClassPrediction).label,
    'high'
  )
})

Deno.test('multi label classifier returns active labels and scores', async () => {
  const pattern = await FM.train({
    config: { epochs: 32, hashSize: 512 },
    data: [
      { title: 'new battery technology improves range', tags: ['energy', 'technology'] },
      { title: 'central bank raises interest rate', tags: ['business', 'finance'] },
      { title: 'researchers publish new AI model', tags: ['technology', 'research'] },
      { title: 'solar energy battery storage project', tags: ['energy', 'technology'] }
    ],
    target: 'tags'
  })
  const result = FM.load(pattern).predict({
    title: 'electric vehicle battery startup raises funding'
  })['tags'] as Types.FmMultiPrediction
  Assert.assertEquals(result.labels.includes('energy'), true)
  Assert.assertEquals(
    result.labels.every((label) => result.scores[label]! >= 0.5),
    true
  )
  Assert.assertEquals(Object.keys(result.scores).sort(), [
    'business',
    'energy',
    'finance',
    'research',
    'technology'
  ])
  Assert.assertEquals(result.confidence > 0 && result.confidence <= 1, true)
})

Deno.test('multi target classifier predicts all targets', async () => {
  const pattern = await FM.train({
    data: [
      { area: 96, rooms: 3, type: 'house', furnished: 'yes' },
      { area: 54, rooms: 2, type: 'apartment', furnished: 'no' },
      { area: 120, rooms: 4, type: 'house', furnished: 'no' },
      { area: 62, rooms: 2, type: 'apartment', furnished: 'yes' }
    ],
    target: ['type', 'furnished']
  })
  const model = FM.load(pattern)
  const prediction = model.predict({ area: 90, rooms: 3 })
  Assert.assertEquals(
    (prediction['type'] as Types.FmClassPrediction).label,
    'house'
  )
  Assert.assertEquals(
    (prediction['furnished'] as Types.FmClassPrediction).label,
    'no'
  )
})

Deno.test('small numeric table uses expanded ridge features', async () => {
  const rows = [
    { x: -1, y: -1, label: 'zero' },
    { x: -1, y: 1, label: 'one' },
    { x: 1, y: -1, label: 'one' },
    { x: 1, y: 1, label: 'zero' },
    { x: -1, y: -1, label: 'zero' },
    { x: -1, y: 1, label: 'one' },
    { x: 1, y: -1, label: 'one' },
    { x: 1, y: 1, label: 'zero' },
    { x: -1, y: -1, label: 'zero' },
    { x: -1, y: 1, label: 'one' },
    { x: 1, y: -1, label: 'one' },
    { x: 1, y: 1, label: 'zero' }
  ]
  const pattern = await FM.train({ data: rows, target: 'label' })
  const stored = decode(pattern)
  const feature = stored['feature'] as Record<string, unknown>
  const model = FM.load(pattern)
  Assert.assertEquals(feature['expand'], true)
  Assert.assertEquals(
    (model.predict({ x: -1, y: -1 })['label'] as Types.FmClassPrediction).label,
    'zero'
  )
  Assert.assertEquals(
    (model.predict({ x: -1, y: 1 })['label'] as Types.FmClassPrediction).label,
    'one'
  )
  Assert.assertEquals(
    (model.predict({ x: 1, y: -1 })['label'] as Types.FmClassPrediction).label,
    'one'
  )
  Assert.assertEquals(
    (model.predict({ x: 1, y: 1 })['label'] as Types.FmClassPrediction).label,
    'zero'
  )
  const extreme = model.predict({ x: 1e308, y: -1e308 })['label'] as Types.FmClassPrediction
  Assert.assertEquals(Object.values(extreme.probabilities).every(Number.isFinite), true)
  Assert.assertEquals(
    Math.abs(Object.values(extreme.probabilities).reduce((sum, value) => sum + value, 0) - 1) <
      1e-12,
    true
  )
})

Deno.test('tabular train predict and pattern output', async () => {
  const pattern = await FM.train({
    config: { epochs: 8, seed: 0 },
    data: table,
    target: 'result'
  })
  const model = FM.load(pattern)
  const prediction = model.predict({ temperature: 88, pressure: 39 })
  const asyncPrediction = await model.predictAsync({ temperature: 88, pressure: 39 })
  const result = prediction['result'] as Types.FmClassPrediction
  Assert.assertEquals(pattern.startsWith('FM1.'), true)
  Assert.assertEquals(
    [...pattern].every((character) => {
      const code = character.charCodeAt(0)
      return code >= 32 && code <= 126
    }),
    true
  )
  Assert.assertEquals(asyncPrediction, prediction)
  Assert.assertEquals(result.label, 'fail')
  Assert.assertEquals(Object.keys(result.probabilities), ['pass', 'fail'])
  Assert.assertEquals(
    Math.abs(Object.values(result.probabilities).reduce((sum, value) => sum + value, 0) - 1) <
      1e-12,
    true
  )
})

Deno.test('text classifier predicts routing labels', async () => {
  const pattern = await FM.train({
    config: { epochs: 32, hashSize: 512 },
    data: [
      { text: 'refund my card payment', label: 'billing' },
      { text: 'billing invoice refund card', label: 'billing' },
      { text: 'reset password account login', label: 'account' },
      { text: 'account password reset login', label: 'account' },
      { text: 'track package shipping delivery', label: 'shipping' },
      { text: 'shipping package delivery status', label: 'shipping' }
    ],
    target: 'label'
  })
  const model = FM.load(pattern)
  const billing = model.predict({ text: 'card refund billing' })['label'] as Types.FmClassPrediction
  const account = model.predict({ text: 'account login reset' })['label'] as Types.FmClassPrediction
  const shipping = model.predict({ text: 'shipping package tracking' })[
    'label'
  ] as Types.FmClassPrediction
  Assert.assertEquals(billing.label, 'billing')
  Assert.assertEquals(account.label, 'account')
  Assert.assertEquals(shipping.label, 'shipping')
  Assert.assertEquals(Object.keys(shipping.probabilities), ['billing', 'account', 'shipping'])
})
