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
