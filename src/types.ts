/**
 * Public API contract.
 * @description Exposes load and train entry points.
 */
export type FmApi = {
  /** Load model from pattern */
  load(pattern: string): FmModel
  /** Train model and return pattern */
  train(input: FmTrainInput): Promise<string>
}

/**
 * Single class prediction result.
 * @description Holds chosen label, confidence, and probabilities.
 */
export type FmClassPrediction = {
  /** Predicted class label */
  label: string
  /** Confidence of predicted label */
  confidence: number
  /** Probability per class label */
  probabilities: Record<string, number>
}

/**
 * Training configuration values.
 * @description Controls training loop and feature hashing.
 */
export type FmConfig = {
  /** Random seed value */
  seed: number
  /** Number of training epochs */
  epochs: number
  /** Learning rate for updates */
  learningRate: number
  /** Regularization strength value */
  regularization: number
  /** Number of hash buckets */
  hashSize: number
}

/**
 * Feature specification values.
 * @description Describes feature extraction and normalization state.
 */
export type FmFeatureSpec = {
  /** Feature source kind */
  kind: 'table' | 'image' | 'audio'
  /** Numeric feature normalization slots */
  numbers: {
    /** Feature field name */
    name: string
    /** Mean value for normalization */
    mean: number
    /** Standard deviation for normalization */
    std: number
  }[]
  /** Text field names for hashing */
  strings: string[]
  /** Number of hash buckets */
  hashSize: number
  /** Hash salt value */
  salt: number
  /** Media field name */
  mediaField: string
  /** Enable expanded numeric features */
  expand?: boolean
}

/**
 * Loaded model interface.
 * @description Provides synchronous and asynchronous prediction methods.
 */
export type FmModel = {
  /** Predict synchronously from sample */
  predict(sample: Record<string, unknown>): FmPredictions
  /** Predict asynchronously from sample */
  predictAsync(sample: Record<string, unknown>): Promise<FmPredictions>
}

/**
 * Multi label prediction result.
 * @description Holds active labels, confidence, and scores.
 */
export type FmMultiPrediction = {
  /** Active predicted labels */
  labels: string[]
  /** Confidence of active labels */
  confidence: number
  /** Score per label */
  scores: Record<string, number>
}

/**
 * Prediction variant union.
 * @description Covers class and multi label predictions.
 */
export type FmPrediction = FmClassPrediction | FmMultiPrediction

/**
 * Prediction map by target.
 * @description Maps target names to prediction values.
 */
export type FmPredictions = Record<string, FmPrediction>

/**
 * Stored model payload.
 * @description Contains version, feature spec, and targets.
 */
export type FmStoredModel = {
  /** Format version number */
  version: number
  /** Feature specification data */
  feature: FmFeatureSpec
  /** Target model definitions */
  targets: FmTargetModel[]
}

/**
 * Target kind values.
 * @description Supports class and labels target kinds.
 */
export type FmTargetKind = 'class' | 'labels'

/**
 * Stored target model.
 * @description Holds target metadata and learned weights.
 */
export type FmTargetModel = {
  /** Target name key */
  name: string
  /** Target kind value */
  kind: FmTargetKind
  /** Class or label names */
  labels: string[]
  /** Learned weight matrix */
  weights: number[][]
}

/**
 * Training input payload.
 * @description Holds config, rows, and target names.
 */
export type FmTrainInput = {
  /** Optional training configuration */
  config?: Partial<FmConfig>
  /** Training row objects */
  data: Record<string, unknown>[]
  /** Target field name list */
  target: string | string[]
}
