import { getAgentTools, resolveAgentToolCall } from '../src/lib/agentTools'
import { mustRefuseToolCallsAtHop, MAX_AGENT_PROVIDER_HOPS } from '../src/lib/agentChat'
import { inspectGgufHeader } from '../src/lib/gguf'
import { buildAgentPy, isLoopbackOllamaUrl } from '../src/lib/agentPy'

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

assert(MAX_AGENT_PROVIDER_HOPS === 3, 'the provider-turn budget should be explicit')
assert(!mustRefuseToolCallsAtHop(0, 1) && !mustRefuseToolCallsAtHop(1, 1),
  'tool requests in the first two provider responses can be handled normally')
assert(mustRefuseToolCallsAtHop(2, 1) && mustRefuseToolCallsAtHop(2, 6),
  'tool requests in the final provider response must be refused without execution')
assert(!mustRefuseToolCallsAtHop(2, 0), 'a final text-only response should not be refused')

const ggufHeader = new Uint8Array(24)
ggufHeader.set([71, 71, 85, 70], 0)
const ggufView = new DataView(ggufHeader.buffer)
ggufView.setUint32(4, 3, true)
ggufView.setBigUint64(8, 32n, true)
ggufView.setBigUint64(16, 18n, true)
assert(inspectGgufHeader(ggufHeader, 1024).version === 3,
  'supported GGUF v3 header should parse for early UI preflight')
let rejectedGguf = false
try { inspectGgufHeader(new Uint8Array(24), 1024) } catch { rejectedGguf = true }
assert(rejectedGguf, 'non-GGUF files must be rejected before upload')

const train = resolveAgentToolCall(
  { function: { name: 'train_cnn', arguments: '{"dataset":"mnist","epochs":3}' } },
  'fashion', 5, true,
)
assert(train.kind === 'train_cnn' && train.dataset === 'mnist' && train.epochs === 3,
  'valid training request should be normalized')

const fallback = resolveAgentToolCall(
  { function: { name: 'train_cnn', arguments: '{"epochs":99}' } },
  'fashion', 5, true,
)
assert(fallback.kind === 'train_cnn' && fallback.dataset === 'fashion' && fallback.epochs === 10,
  'missing dataset should use current selection and epochs should be capped')

const unsupported = resolveAgentToolCall(
  { function: { name: 'run_shell', arguments: '{"command":"format C:"}' } },
  'mnist', 1, true,
)
assert(unsupported.kind === 'unsupported' && unsupported.toolName === 'run_shell',
  'a model must not smuggle in tools that CNNbuddy did not offer')

const disabled = resolveAgentToolCall(
  { function: { name: 'train_cnn', arguments: '{"dataset":"mnist","epochs":1}' } },
  'mnist', 1, false,
)
assert(disabled.kind === 'unsupported' && disabled.toolName === 'train_cnn',
  'a provider cannot use the training tool when the user has not enabled it')
const disabledToolsPayload = JSON.stringify({ tools: getAgentTools(false) })
assert(disabledToolsPayload === '{}',
  'train_cnn must not be advertised when the skill is disabled')
const availableTools = getAgentTools(true)
assert(availableTools?.[0]?.function.name === 'train_cnn',
  'train_cnn should be advertised only when local training is enabled and available')
const browserTools = getAgentTools(false, true)
assert(browserTools?.some((tool) => tool.function.name === 'sandbox_navigate'),
  'sandbox browser actions should be advertised only when the desktop browser skill is enabled')
assert(!getAgentTools(false, false, false),
  'no action tools should be sent when every action skill is disabled')
const browserNavigation = resolveAgentToolCall(
  { function: { name: 'sandbox_navigate', arguments: '{"url":"https://example.com"}' } },
  'mnist', 1, false, true, false,
)
assert(browserNavigation.kind === 'sandbox_navigate' && browserNavigation.url === 'https://example.com',
  'valid browser navigation requests should preserve the exact public URL for main-process checks')
const browserDisabled = resolveAgentToolCall(
  { function: { name: 'sandbox_submit', arguments: '{"formIndex":0}' } },
  'mnist', 1, false, false, false,
)
assert(browserDisabled.kind === 'unsupported',
  'browser requests must not work if the browser skill is off')
const browserBadIndex = resolveAgentToolCall(
  { function: { name: 'sandbox_click', arguments: '{"index":80}' } },
  'mnist', 1, false, true, false,
)
assert(browserBadIndex.kind === 'invalid', 'browser control indexes must be bounded')
const browserExtra = resolveAgentToolCall(
  { function: { name: 'sandbox_fill', arguments: '{"index":0,"text":"hello","file":"secret"}' } },
  'mnist', 1, false, true, false,
)
assert(browserExtra.kind === 'invalid', 'browser tools must reject unexpected arguments')
const prediction = resolveAgentToolCall(
  { function: { name: 'predict_with_current_cnn', arguments: '{}' } },
  'mnist', 1, false, false, true,
)
assert(prediction.kind === 'predict_with_current_cnn', 'CNN prediction must be offered only with a selected model and image')
const predictionDisabled = resolveAgentToolCall(
  { function: { name: 'predict_with_current_cnn', arguments: '{}' } },
  'mnist', 1, false, false, false,
)
assert(predictionDisabled.kind === 'unsupported', 'CNN prediction must be disabled until a model and image are selected')

const malformed = resolveAgentToolCall(
  { function: { name: 'train_cnn', arguments: '{broken' } },
  'mnist', 1, true,
)
assert(malformed.kind === 'invalid', 'malformed arguments must never become an action')

assert(isLoopbackOllamaUrl('http://localhost:11434'), 'localhost Ollama URL should be accepted')
assert(isLoopbackOllamaUrl('http://[::1]:11434/'), 'IPv6 loopback Ollama URL should be accepted')
assert(!isLoopbackOllamaUrl('https://models.example.com'), 'a remote URL must not be treated as local')
assert(!isLoopbackOllamaUrl('http://localhost:11434?next=remote'), 'local URL queries must be refused')

const localScript = buildAgentPy({
  name: 'Sage', emoji: '🦉', persona: 'Helpful.', provider: 'local',
  baseUrl: 'https://models.example.com', model: 'tiny:latest', temperature: 0.2,
  skills: { teach: true, design: true, train: false },
}, '', '')
assert(localScript.includes('LOCAL_ONLY = True') && localScript.includes('"http://localhost:11434"'),
  'a local download must use a safe loopback default even if the form contains a remote address')
assert(localScript.includes('API_KEY = ""') && !localScript.includes('OPENAI_API_KEY'),
  'a local download must not read or forward an OpenAI key')
assert(localScript.includes('if API_KEY and not LOCAL_ONLY:'),
  'local downloads must never send an Authorization header')
assert(localScript.includes('ProxyHandler({})') && localScript.includes('HTTPRedirectHandler'),
  'a local download must bypass proxies and refuse redirects')
assert(localScript.includes('base_url = BASE_URL')
  && localScript.includes('parsed = urlsplit(base_url)')
  && !localScript.includes('        BASE_URL = "https://api.openai.com"'),
  'the generated Python agent must validate its provider URL without shadowing the module-level default')
assert(localScript.includes('r.read(2 * 1024 * 1024 + 1)'),
  'downloaded agents must cap provider response reads')

const cloudScript = buildAgentPy({
  name: 'Sage', emoji: '🦉', persona: 'Helpful.', provider: 'openai',
  baseUrl: 'https://api.openai.com', model: 'gpt-4o-mini', temperature: 0.2,
  skills: { teach: true, design: true, train: false },
}, '', '')
assert(cloudScript.includes('host != "api.openai.com"')
  && cloudScript.includes('parsed.scheme != "https"')
  && cloudScript.includes('base_url = "https://api.openai.com"')
  && cloudScript.includes('base_url + "/v1/chat/completions"'),
  'a downloaded OpenAI agent must not forward its key to a custom URL')
assert(cloudScript.includes('API_KEY = os.environ.get("OPENAI_API_KEY", "")'),
  'a downloaded cloud agent should still read the user-provided OpenAI key')

console.log('agent tool and provider URL safety checks: all passed')
