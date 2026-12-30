<div align="center">

<img src="./assets/preview.webp" alt="FM Classifier Preview" width="100%">

</div>

## What is FM Classifier?

FM Classifier lets you train a model from example rows and predict labels for new data. It works with text, tables, images, and audio, supports single-label, multi-label, and multiple targets, and saves the model as one portable pattern string that you can load later.

## Installation

**Deno:**

```bash
deno add npm:@neabyte/fm-classifier
```

**npm:**

```bash
npm install @neabyte/fm-classifier
```

**CDN (esm.sh):**

```html
<script type="module">
  import FM from 'https://esm.sh/@neabyte/fm-classifier'
</script>
```

Media decoding on Node and Deno requires `ffmpeg` on `PATH`. Browser media prediction uses `predictAsync` and browser image and audio decoders.

## Usage

> [!NOTE]
> Classifier results can be improved further through better feature maps, parameter sweeps, and dataset quality.

```ts
import FM from '@neabyte/fm-classifier'

// Train a simple pass or fail classifier
const pattern = await FM.train({
  config: {
    epochs: 8,
    seed: 0
  },
  data: [
    { temperature: 70, pressure: 31, result: 'pass' },
    { temperature: 95, pressure: 44, result: 'fail' },
    { temperature: 74, pressure: 33, result: 'pass' },
    { temperature: 91, pressure: 42, result: 'fail' }
  ],
  target: 'result'
})

// Load the pattern and predict one row
const model = FM.load(pattern)
model.predict({ temperature: 88, pressure: 39 })
// {
//   result: {
//     label: 'fail',
//     confidence: 0.85,
//     probabilities: { pass: 0.15, fail: 0.85 }
//   }
// }
```

Text classification uses the same input shape. Put text in any string field, and the library hashes it automatically.

```ts
// Train a support ticket routing classifier
const pattern = await FM.train({
  config: {
    epochs: 32,
    hashSize: 2048
  },
  data: [
    { subject: 'card declined at checkout', department: 'billing' },
    { subject: 'cannot reset my password', department: 'account' },
    { subject: 'where is my order', department: 'shipping' },
    { subject: 'card was charged twice', department: 'billing' }
  ],
  target: 'department'
})

// Load pattern and route a new ticket
const model = FM.load(pattern)
model.predict({ subject: 'my package has not arrived yet' })
// {
//   department: {
//     label: 'account',
//     confidence: 0.97,
//     probabilities: { billing: 0.00, account: 0.97, shipping: 0.03 }
//   }
// }
```

## API

### train

```ts
FM.train(input)
```

Trains a classifier and returns a printable ASCII `FM1.` pattern string. Feature types, label names, and feature statistics are derived from `data` and `target`.

- `input.data` `<Record<string, unknown>[]>`: Non-empty array of row objects.
- `input.target` `<string | string[]>`: One target field or a list of target fields.
- `input.config` `<Partial<FmConfig>>`: Optional training settings.
- Returns: `<Promise<string>>` self-contained pattern string.

### load

```ts
FM.load(pattern)
```

Loads a pattern string and returns a model with `predict` and `predictAsync` methods.

- `pattern` `<string>`: Pattern produced by `FM.train`.
- Returns: `<FmModel>`.
- Throws: `SyntaxError` for malformed pattern payloads, `RangeError` for invalid model metadata, and `TypeError` for invalid feature specifications.

### predict

```ts
model.predict(sample)
```

Predicts all targets for one sample synchronously. Media samples use the synchronous Node or Deno decoder and require `ffmpeg`.

- `sample` `<Record<string, unknown>>`: Input row with the same feature fields used during training.
- Returns: `<FmPredictions>` with one entry per target.

### predictAsync

```ts
await model.predictAsync(sample)
```

Predicts all targets for one sample asynchronously. In browser environments, media samples are decoded with browser APIs.

- `sample` `<Record<string, unknown>>`: Input row with the same feature fields used during training.
- Returns: `<Promise<FmPredictions>>`.

## Prediction Formats

### Single-label class

```ts
model.predict({ review: 'the item arrived early and works well' })
// {
//   sentiment: {
//     label: 'positive',
//     confidence: 0.91,
//     probabilities: { negative: 0.09, positive: 0.91 }
//   }
// }
```

### Multi-target class

```ts
// Train one model for two property targets
const pattern = await FM.train({
  data: [
    { area: 96, rooms: 3, type: 'house', furnished: 'yes' },
    { area: 54, rooms: 2, type: 'apartment', furnished: 'no' },
    { area: 120, rooms: 4, type: 'house', furnished: 'no' }
  ],
  target: ['type', 'furnished']
})

// Load pattern and predict both property targets
const model = FM.load(pattern)
model.predict({ area: 72, rooms: 3 })
// {
//   type: {
//     label: 'house',
//     confidence: 0.59,
//     probabilities: { house: 0.59, apartment: 0.41 }
//   },
//   furnished: {
//     label: 'no',
//     confidence: 0.81,
//     probabilities: { yes: 0.19, no: 0.81 }
//   }
// }
```

### Multi-label class

```ts
// Train multi-label tag classifier from articles
const pattern = await FM.train({
  data: [
    { title: 'new battery technology improves range', tags: ['energy', 'technology'] },
    { title: 'central bank raises interest rate', tags: ['business', 'finance'] },
    { title: 'researchers publish new AI model', tags: ['technology', 'research'] }
  ],
  target: 'tags'
})

// Load pattern and predict matching article tags
const model = FM.load(pattern)
model.predict({ title: 'electric vehicle battery startup raises funding' })
// {
//   tags: {
//     labels: ['energy', 'technology'],
//     confidence: 0.95,
//     scores: { energy: 1.00, technology: 0.89, business: 0.11, finance: 0.11, research: 0.00 }
//   }
// }
```

## Media Classifiers

Image and audio rows use base64 data URIs in a string field. The library detects the media field automatically when every training row uses the same media type.

### Image classifier

```ts
// Train image defect classifier from base64 samples
const pattern = await FM.train({
  config: {
    epochs: 8,
    seed: 0
  },
  data: [
    { image: 'data:image/png;base64,...', defect: 'ok' },
    { image: 'data:image/png;base64,...', defect: 'scratch' },
    { image: 'data:image/png;base64,...', defect: 'dent' },
    { image: 'data:image/png;base64,...', defect: 'ok' }
  ],
  target: 'defect'
})

// Load pattern and classify a part image
const model = FM.load(pattern)
model.predict({ image: 'data:image/png;base64,...' })
// {
//   defect: {
//     label: 'scratch',
//     confidence: 0.88,
//     probabilities: { ok: 0.05, scratch: 0.88, dent: 0.07 }
//   }
// }
```

### Audio classifier

```ts
// Train sound event classifier from base64 audio
const pattern = await FM.train({
  config: {
    epochs: 8,
    seed: 0
  },
  data: [
    { audio: 'data:audio/wav;base64,...', event: 'alarm' },
    { audio: 'data:audio/wav;base64,...', event: 'knock' },
    { audio: 'data:audio/wav;base64,...', event: 'glass_break' },
    { audio: 'data:audio/wav;base64,...', event: 'knock' }
  ],
  target: 'event'
})

// Load pattern and classify a sound event
const model = FM.load(pattern)
model.predict({ audio: 'data:audio/wav;base64,...' })
// {
//   event: {
//     label: 'alarm',
//     confidence: 0.9,
//     probabilities: { alarm: 0.9, knock: 0.06, glass_break: 0.04 }
//   }
// }
```

## Feature Maps

| Kind          | Feature map                                                            |
| ------------- | ---------------------------------------------------------------------- |
| Table numeric | Numeric columns standardized, with quadratic terms for small tables    |
| Table string  | Whole-text hash plus hashed character 3-gram and 4-gram counts         |
| Image         | 8x8 RGB pixels plus 8-bin luminance histogram, standardized per sample |
| Audio         | 16 log FFT bands plus 4 RMS segments from 2 seconds at 8 kHz           |

For small numeric tables, quadratic expansion is paired with a closed-form ridge readout. Other feature maps use softmax or sigmoid gradient descent.

## Training Config

| Option           | Default | Description                                  |
| ---------------- | ------: | -------------------------------------------- |
| `seed`           |     `0` | Hash salt and deterministic training seed    |
| `epochs`         |     `8` | Gradient descent epochs for non-ridge models |
| `learningRate`   |     `2` | Gradient descent step size                   |
| `regularization` |  `0.01` | L2 penalty on non-bias weights               |
| `hashSize`       |   `128` | Number of hashed string feature buckets      |

Text classification usually improves with `hashSize` from 1024 to 4096 and `epochs` from 32 to 80. Image and audio models often improve with 32 to 80 epochs. Quadratic ridge tables ignore `epochs` and `learningRate`.

## Pattern Format

Patterns start with `FM1.` followed by base64 encoded JSON. The JSON stores the feature specification and learned target weights. The pattern is printable ASCII and is sufficient for `FM.load` without extra state or sidecar files.

## Testing

```bash
deno task check
```

```bash
deno task test
```

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
