// Offline quick-export checks — runs without the backend (CI-friendly).
import { generatePythonCode, generateKerasCode, generateDdpTrainingScript, generatePipelineTrainingScript } from '../src/lib/types'
import { simulateShapes, datasetMeta } from '../src/lib/simulate'
import { estimateParams } from '../src/lib/registry'

const starter: any[] = [
  { id: '1', type: 'conv2d', label: 'Conv2D', params: { filters: 32, kernel: 3, stride: 1, padding: 1 } },
  { id: '2', type: 'activation', label: 'Leaky ReLU', params: { kind: 'leaky_relu' } },
  { id: '3', type: 'maxpool', label: 'MaxPool', params: { size: 2, stride: 2 } },
  { id: '4', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 16 } },
  { id: '5', type: 'activation', label: 'GELU', params: { kind: 'gelu' } },
  { id: '6', type: 'avgpool', label: 'AvgPool', params: { size: 2, stride: 2 } },
  { id: '7', type: 'flatten', label: 'Flatten', params: {} },
  { id: '8', type: 'dense', label: 'Dense', params: { units: 128 } },
  { id: '9', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const noFlatten: any[] = [
  { id: '1', type: 'conv2d', label: 'Conv2D', params: { filters: 8, kernel: 3, stride: 1, padding: 1 } },
  { id: '2', type: 'activation', label: 'ReLU', params: { kind: 'relu' } },
  { id: '3', type: 'maxpool', label: 'MaxPool', params: { size: 2, stride: 2 } },
  { id: '4', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const resblockModel: any[] = [
  { id: '1', type: 'resblock', label: 'Residual Block', params: { filters: 32, stride: 1 } },
]
const bnAfterFlatten: any[] = [
  { id: '1', type: 'conv2d', label: 'Conv2D', params: { filters: 4, kernel: 3, stride: 1, padding: 1 } },
  { id: '2', type: 'flatten', label: 'Flatten', params: {} },
  { id: '3', type: 'batchnorm', label: 'BatchNorm', params: {} },
  { id: '4', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const flatThenConv: any[] = [
  { id: '1', type: 'flatten', label: 'Flatten', params: {} },
  { id: '2', type: 'conv2d', label: 'Conv2D', params: { filters: 4, kernel: 3, stride: 1, padding: 1 } },
]

const assert = (cond: any, msg: string) => { if (!cond) throw new Error('ASSERT FAILED: ' + msg) }
const refuses = (fn: () => string, needle: string) => {
  try { fn(); throw new Error('expected refusal, got output') } catch (e: any) {
    assert(String(e?.message ?? e).includes(needle), `refusal message should mention "${needle}", got: ${e?.message ?? e}`)
  }
}

const torchStarter = generatePythonCode(starter as any, 'cifar10')
assert(torchStarter.includes('nn.LeakyReLU()'), 'torch starter keeps LeakyReLU')
assert(torchStarter.includes('groups=16'), 'torch starter keeps depthwise groups')
assert(torchStarter.includes('nn.AvgPool2d'), 'torch starter keeps AvgPool')

const kerasStarter = generateKerasCode(starter as any, 'cifar10')
assert(kerasStarter.includes('groups=16'), 'keras starter keeps depthwise groups')
assert(!/activation="relu"/.test(kerasStarter) && !/activation='relu'/.test(kerasStarter), 'keras starter has no baked-in Dense/Conv activation')

const torchNoFlat = generatePythonCode(noFlatten as any, 'mnist')
assert(torchNoFlat.includes('nn.Flatten()') && torchNoFlat.includes('nn.Linear(1568'), 'torch auto-flatten before Dense')
assert(generateKerasCode(noFlatten as any, 'mnist').includes('layers.Flatten()'), 'keras auto-flatten before Dense')

assert(generatePythonCode(bnAfterFlatten as any, 'mnist').includes('nn.BatchNorm1d('), 'torch BN after flatten is 1-D')

refuses(() => generatePythonCode(resblockModel as any, 'mnist'), 'Residual')
refuses(() => generateKerasCode(resblockModel as any, 'mnist'), 'Residual')
// Spreadsheet models DO train from the canvas now — the refusal is about code
// export not covering them yet, so the message must say "spreadsheet".
refuses(() => generatePythonCode(starter as any, 'csv:data'), 'spreadsheet')
refuses(() => generateKerasCode(starter as any, 'csv:data'), 'spreadsheet')
refuses(() => generatePythonCode(flatThenConv as any, 'mnist'), 'Flatten')
refuses(() => generateKerasCode(flatThenConv as any, 'mnist'), 'Flatten')

// ── Global Average Pooling: the Dense after it reads `channels`, not channels×w×h ──
const gapModel: any[] = [
  { id: 'a', type: 'conv2d', label: 'Conv2D', params: { filters: 32, kernel: 3, stride: 1, padding: 1 } },
  { id: 'b', type: 'activation', label: 'ReLU', params: { kind: 'relu' } },
  { id: 'c', type: 'maxpool', label: 'MaxPool', params: { size: 2, stride: 2 } },
  { id: 'd', type: 'conv2d', label: 'Conv2D', params: { filters: 64, kernel: 3, stride: 1, padding: 1 } },
  { id: 'e', type: 'gap', label: 'Global Avg Pool', params: {} },
  { id: 'f', type: 'dropout', label: 'Dropout', params: { rate: 0.3 } },
  { id: 'g', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const gapSteps = simulateShapes(gapModel as any, datasetMeta('cifar10'))
assert(gapSteps[4].outShape === '1×1×64', `GAP collapses the grid to 1×1 (got ${gapSteps[4].outShape})`)
const torchGap = generatePythonCode(gapModel as any, 'cifar10')
assert(torchGap.includes('nn.AdaptiveAvgPool2d(1)'), 'quick export emits the PyTorch GAP layer')
assert(torchGap.includes('nn.Flatten()'), 'quick export flattens after GAP so Linear can read it')
assert(torchGap.includes('nn.Linear(64, 10)'), 'Dense after GAP reads channels, not channels×w×h')
assert(!torchGap.includes('nn.Linear(1024, 10)'), 'GAP must not leave a Flatten-sized Dense behind')
const kerasGap = generateKerasCode(gapModel as any, 'cifar10')
assert(kerasGap.includes('layers.GlobalAveragePooling2D()'), 'Keras export uses GlobalAveragePooling2D')
assert(!kerasGap.includes('layers.Flatten(),'), 'Keras GAP already flattens — no extra Flatten emitted')

// ── SE Block: real in training, but the offline quick export must refuse honestly ──
const seModel: any[] = [
  { id: 'a', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 1 } },
  { id: 'b', type: 'seblock', label: 'SE Block', params: { reduction: 8 } },
  { id: 'c', type: 'flatten', label: 'Flatten', params: {} },
  { id: 'd', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const seSteps = simulateShapes(seModel as any, datasetMeta('cifar10'))
assert(seSteps[1].outShape === seSteps[1].inShape, 'SE leaves the shape untouched')
refuses(() => generatePythonCode(seModel as any, 'cifar10'), 'SE Block')
refuses(() => generateKerasCode(seModel as any, 'cifar10'), 'SE Block')
const withoutSe = estimateParams([seModel[0], seModel[2], seModel[3]] as any, 'cifar10')
const withSe = estimateParams(seModel as any, 'cifar10')
assert(withoutSe !== null && withSe !== null && withSe > withoutSe, `estimateParams counts the SE gate (${withoutSe} → ${withSe})`)
// Same conv stack, two different heads: GAP must estimate far fewer parameters
// than Flatten. This is the whole reason the block exists on 64×64 photos.
const sameStackFlatten: any[] = [...gapModel.slice(0, 4), { id: 'e2', type: 'flatten', label: 'Flatten', params: {} }, gapModel[5], gapModel[6]]
const flattenParams = estimateParams(sameStackFlatten as any, 'cifar10')!
const gapParams = estimateParams(gapModel as any, 'cifar10')!
assert(gapParams < flattenParams, `GAP head (${gapParams}) must be smaller than a Flatten head (${flattenParams})`)
assert(flattenParams / gapParams > 5, `GAP should cut this model by several times over (${flattenParams} → ${gapParams})`)

// ── the 2026 block batch: shapes, emitted code, and honest refusals ──────────
const shapeBatch: any[] = [
  { id: 'a', type: 'pad', label: 'Pad', params: { size: 1, kind: 'zero' } },
  { id: 'b', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 0 } },
  { id: 'c', type: 'groupnorm', label: 'GroupNorm', params: { groups: 4 } },
  { id: 'd', type: 'adaptivepool', label: 'Pool to size', params: { size: 4, kind: 'avg' } },
  { id: 'e', type: 'convtranspose', label: 'Upsample Conv', params: { filters: 8, kernel: 4, stride: 2, padding: 1 } },
  { id: 'f', type: 'globalmaxpool', label: 'Global Max Pool', params: {} },
  { id: 'g', type: 'alphadropout', label: 'Alpha Dropout', params: { rate: 0.2 } },
  { id: 'h', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const batchSteps = simulateShapes(shapeBatch as any, datasetMeta('cifar10'))
assert(batchSteps[0].outShape === '34×34×3', `pad grows the picture by the border (got ${batchSteps[0].outShape})`)
assert(batchSteps[1].outShape === '32×32×16', `a 3×3 conv with no padding takes the border back off (got ${batchSteps[1].outShape})`)
assert(batchSteps[3].outShape === '4×4×16', `pool-to-size lands on exactly 4×4 (got ${batchSteps[3].outShape})`)
assert(batchSteps[4].outShape === '8×8×8', `upsample conv doubles the picture (got ${batchSteps[4].outShape})`)
assert(batchSteps[5].outShape === '1×1×8', `global max pool leaves one value per map (got ${batchSteps[5].outShape})`)
const torchBatch = generatePythonCode(shapeBatch as any, 'cifar10')
assert(torchBatch.includes('nn.ZeroPad2d(1)'), 'quick export emits ZeroPad2d')
assert(torchBatch.includes('nn.GroupNorm(4, 16)'), 'quick export emits GroupNorm with the channel count')
assert(torchBatch.includes('nn.AdaptiveAvgPool2d(4)'), 'quick export emits adaptive average pooling')
assert(torchBatch.includes('nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1)'), 'quick export emits the learned upsampler')
assert(torchBatch.includes('nn.AdaptiveMaxPool2d(1)'), 'quick export emits global max pooling')
assert(torchBatch.includes('nn.AlphaDropout(0.2)'), 'quick export emits Alpha Dropout')
assert(torchBatch.includes('nn.Linear(8, 10)'), 'the Dense after global max pooling reads channels only')
// Keras Sequential cannot express Pool-to-size or Pixel Shuffle, so its own batch
// leaves them out — and the refusal for them is checked further down.
const kerasBatchModel: any[] = shapeBatch.filter((l: any) => l.type !== 'adaptivepool')
const kerasBatch = generateKerasCode(kerasBatchModel as any, 'cifar10')
assert(kerasBatch.includes('layers.ZeroPadding2D(1)'), 'Keras export emits ZeroPadding2D')
assert(kerasBatch.includes('layers.Conv2DTranspose(8, 4, strides=2, padding="same")'), 'Keras export emits Conv2DTranspose')
assert(kerasBatch.includes('layers.GlobalMaxPooling2D()'), 'Keras export emits GlobalMaxPooling2D')
assert(kerasBatch.includes('layers.AlphaDropout(0.2)'), 'Keras export emits AlphaDropout')
assert(kerasBatch.includes('layers.GroupNormalization(groups=4)'), 'Keras export emits GroupNormalization')

// Blocks that need a class of their own: quick export refuses and points at the backend.
for (const [type, params, needle] of [
  ['bottleneck', { filters: 16, stride: 1 }, 'Bottleneck'],
  ['invertedresidual', { filters: 32, stride: 1, expand: 4 }, 'Inverted Residual'],
  ['spatialattention', { kernel: 7 }, 'Spatial Attention'],
  ['gaussnoise', { std: 0.05 }, 'Noise'],
] as Array<[string, Record<string, number>, string]>) {
  const model: any[] = [
    { id: 'a', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 1 } },
    { id: 'b', type, label: needle, params },
    { id: 'c', type: 'gap', label: 'Global Avg Pool', params: {} },
    { id: 'd', type: 'dense', label: 'Dense', params: { units: 10 } },
  ]
  refuses(() => generatePythonCode(model as any, 'cifar10'), 'Start the backend')
  refuses(() => generateKerasCode(model as any, 'cifar10'), 'Start the backend')
}
// Pixel Shuffle and Pool-to-size have no Keras Sequential form — refused, with a way forward.
const shuffleModel: any[] = [
  { id: 'a', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 1 } },
  { id: 'b', type: 'pixelshuffle', label: 'Pixel Shuffle', params: { scale: 2 } },
  { id: 'c', type: 'globalmaxpool', label: 'Global Max Pool', params: {} },
  { id: 'd', type: 'dense', label: 'Dense', params: { units: 10 } },
]
const shuffleSteps = simulateShapes(shuffleModel as any, datasetMeta('cifar10'))
assert(shuffleSteps[1].outShape === '64×64×4', `pixel shuffle turns 16 channels at 32×32 into 4 at 64×64 (got ${shuffleSteps[1].outShape})`)
assert(generatePythonCode(shuffleModel as any, 'cifar10').includes('nn.PixelShuffle(2)'), 'quick export emits PixelShuffle for PyTorch')
refuses(() => generateKerasCode(shuffleModel as any, 'cifar10'), 'Pixel Shuffle')
const adaptiveOnly: any[] = [shuffleModel[0], shuffleModel[3]]
refuses(() => generateKerasCode([...adaptiveOnly.slice(0, 1),
  { id: 'x', type: 'adaptivepool', label: 'Pool to size', params: { size: 4, kind: 'avg' } },
  shuffleModel[2], shuffleModel[3]] as any, 'cifar10'), 'Pool-to-size')
refuses(() => generateKerasCode([...adaptiveOnly.slice(0, 1),
  { id: 'y', type: 'pad', label: 'Pad', params: { size: 1, kind: 'reflect' } },
  shuffleModel[2], shuffleModel[3]] as any, 'cifar10'), 'Reflect padding')
// An Upsample Conv whose padding lands between Keras' two options is refused, not fudged.
refuses(() => generateKerasCode([...adaptiveOnly.slice(0, 1),
  { id: 'z', type: 'convtranspose', label: 'Upsample Conv', params: { filters: 8, kernel: 3, stride: 2, padding: 1 } },
  shuffleModel[2], shuffleModel[3]] as any, 'cifar10'), "between Keras' 'valid' and 'same'")
// A picture block below a Flatten is refused by quick export too.
refuses(() => generatePythonCode([
  { id: '1', type: 'conv2d', label: 'Conv2D', params: { filters: 4, kernel: 3, stride: 1, padding: 1 } },
  { id: '2', type: 'flatten', label: 'Flatten', params: {} },
  { id: '3', type: 'upsample', label: 'Resize', params: { scale: 2, mode: 'nearest' } },
  { id: '4', type: 'dense', label: 'Dense', params: { units: 10 } },
] as any, 'cifar10'), 'Flatten')

// Parameter estimates must count the new blocks, or the canvas under-reports.
const head: any[] = [{ id: 'h', type: 'gap', label: 'GAP', params: {} }, { id: 'd', type: 'dense', label: 'Dense', params: { units: 10 } }]
const convStem: any[] = [{ id: 'c', type: 'conv2d', label: 'Conv2D', params: { filters: 16, kernel: 3, stride: 1, padding: 1 } }]
const plain = estimateParams([...convStem, ...head] as any, 'cifar10')!
for (const [type, params] of [
  ['bottleneck', { filters: 4, stride: 1 }],
  ['invertedresidual', { filters: 16, stride: 1, expand: 4 }],
  ['spatialattention', { kernel: 7 }],
  ['groupnorm', { groups: 4 }],
  ['convtranspose', { filters: 8, kernel: 4, stride: 2, padding: 1 }],
] as Array<[string, Record<string, number>]>) {
  const withBlock = estimateParams([...convStem, { id: 'x', type, label: type, params }, ...head] as any, 'cifar10')!
  assert(withBlock > plain, `estimateParams counts ${type} (${plain} → ${withBlock})`)
}
// A bottleneck widens four times over; the estimate has to show that jump.
const narrow = estimateParams([...convStem, { id: 'x', type: 'bottleneck', label: 'Bottleneck', params: { filters: 4, stride: 1 } }, ...head] as any, 'cifar10')!
const wide = estimateParams([...convStem, { id: 'x', type: 'bottleneck', label: 'Bottleneck', params: { filters: 16, stride: 1 } }, ...head] as any, 'cifar10')!
assert(wide > narrow * 3, `a wider bottleneck really is much bigger (${narrow} → ${wide})`)
// Padding and Resize learn nothing, so they must not add a single parameter.
for (const [type, params] of [['upsample', { scale: 2, mode: 'nearest' }], ['pad', { size: 1, kind: 'zero' }]] as Array<[string, Record<string, number>]>) {
  const same = estimateParams([...convStem, { id: 'x', type, label: type, params }, ...head] as any, 'cifar10')!
  assert(same === plain, `${type} adds no parameters of its own (${plain} vs ${same})`)
}
// Pixel Shuffle also learns nothing, but it does change the shape: 16 channels at
// 32×32 become 4 at 64×64, so the Dense after a global pool shrinks by 12 × 10.
const shuffled = estimateParams([...convStem, { id: 'x', type: 'pixelshuffle', label: 'Pixel Shuffle', params: { scale: 2 } }, ...head] as any, 'cifar10')!
assert(shuffled === plain - 12 * 10, `Pixel Shuffle only changes the shape the Dense reads (${plain} → ${shuffled})`)

const starterOut = generatePythonCode(starter as any) // smoke: default arg works
assert(starterOut.includes('num_classes'), 'default dataset arg works')
console.log('quick-export checks: all passed')

// training-script export smoke checks
import { generateTrainingScript } from '../src/lib/types'
const script = generateTrainingScript(noFlatten as any, { dataset: 'fashion', epochs: 7, batchSize: 64, learningRate: 0.0005, optimizer: 'adam', lrSchedule: 'cosine' } as any)
assert(script.includes('EPOCHS = 7'), 'script bakes epochs')
assert(script.includes('BATCH_SIZE = 64'), 'script bakes batch size')
assert(script.includes('datasets.FashionMNIST'), 'script maps fashion→FashionMNIST')
assert(script.includes('nn.Flatten()'), 'script keeps auto-flatten')
assert(script.includes('LR_SCHEDULE = "cosine"') && script.includes('CosineAnnealingLR'), 'script includes selected learning-rate schedule')
// python syntax is verified in CI via py_compile of the emitted file when torch tooling is present

// DDP export smoke checks
const ddp = generateDdpTrainingScript(noFlatten as any, { dataset: 'mnist', epochs: 3, batchSize: 16, learningRate: 0.001, optimizer: 'adam', lrSchedule: 'step' } as any)
assert(ddp.includes('dist.init_process_group'), 'ddp initializes the process group')
assert(ddp.includes('DistributedSampler'), 'ddp shards builtin data across nodes')
assert(ddp.includes('torchrun'), 'ddp explains torchrun')
assert(ddp.includes('LR_SCHEDULE = "step"') && ddp.includes('StepLR'), 'DDP script includes selected learning-rate schedule')
const ddpCustom = generateDdpTrainingScript(noFlatten as any, { dataset: 'custom:cats_dogs', epochs: 3, batchSize: 16, learningRate: 0.001, optimizer: 'adam' } as any)
assert(ddpCustom.includes('ImageFolder'), 'ddp custom uses local ImageFolder shards')
assert(ddpCustom.includes('CNNbuddy_NUM_CLASSES'), 'ddp custom requires class count env')

// Pipeline export smoke checks
const pipe = generatePipelineTrainingScript(noFlatten as any, { dataset: 'mnist', epochs: 2, batchSize: 8, learningRate: 0.001, optimizer: 'adam', lrSchedule: 'cosine' } as any)
assert(pipe.includes('SequentialSlice'), 'pipe uses per-node stage slices')
assert(pipe.includes('CNNbuddy_STAGE_LAYERS'), 'pipe supports hardware-weighted stage assignment')
assert(pipe.includes('_benchmark_score'), 'pipe auto-benchmarks each node')
assert(pipe.includes('all_gather_object'), 'pipe shares benchmark scores LAN-wide')
assert(pipe.includes('_allocate_layers'), 'pipe allocates layers largest-remainder proportional to score')
assert(pipe.includes('dist.send') && pipe.includes('dist.recv'), 'pipe passes activations/gradients over the LAN')
assert(pipe.includes('STAGE_SIZES'), 'pipe sizes stages by node')
assert(pipe.includes('LR_SCHEDULE = "cosine"') && pipe.includes('CosineAnnealingLR'), 'pipeline script includes selected learning-rate schedule')
const pipeCustom = generatePipelineTrainingScript(noFlatten as any, { dataset: 'custom:cats_dogs', epochs: 2, batchSize: 8, learningRate: 0.001, optimizer: 'adam' } as any)
assert(pipeCustom.includes('ImageFolder'), 'pipe custom uses local ImageFolder')
assert(pipeCustom.includes('CNNbuddy_NUM_CLASSES'), 'pipe custom requires class count env')
try { generatePipelineTrainingScript(noFlatten as any, { dataset: 'csv:x' } as any); console.log('FAIL csv pipeline not refused') } catch {}
