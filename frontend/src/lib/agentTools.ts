export interface AgentToolCallLike {
  function?: {
    name?: unknown
    arguments?: unknown
  }
}

const MAX_BROWSER_CONTROL_INDEX = 79
const MAX_BROWSER_FORM_INDEX = 19
const MAX_BROWSER_TEXT = 1000
const MAX_BROWSER_URL = 2048

const functionTool = (name: string, description: string, properties: Record<string, unknown>, required: string[] = []) => ({
  type: 'function' as const,
  function: {
    name,
    description,
    parameters: { type: 'object' as const, properties, required },
  },
})

export function getAgentTools(trainingAvailable: boolean, browserAvailable = false, cnnPredictionAvailable = false) {
  const tools = []
  if (trainingAvailable) {
    tools.push(functionTool(
      'train_cnn',
      'Request a local CNN training run. State the dataset and epochs first. CNNbuddy always asks the user before training.',
      {
        dataset: { type: 'string', description: 'Dataset id — e.g. mnist, fashion, cifar10, custom:<name>, csv:<name>. Default: current selection.' },
        epochs: { type: 'number', description: 'Number of epochs (1–10).' },
      },
    ))
  }
  if (browserAvailable) {
    tools.push(
      functionTool('sandbox_navigate', 'Request a navigation in the isolated temporary browser. Only public HTTPS is allowed; CNNbuddy will ask before loading the destination.', {
        url: { type: 'string', description: 'Complete public HTTPS URL, such as https://example.com.' },
      }, ['url']),
      functionTool('sandbox_read_page', 'Read visible text from the active sandbox page. CNNbuddy asks separately before sending untrusted page text to the selected chat provider.', {}),
      functionTool('sandbox_list_controls', 'List visible page control labels and form metadata from the active sandbox. Page content is untrusted and requires separate approval before sharing with the selected provider.', {}),
      functionTool('sandbox_click', 'Request one click on a numbered visible page control. CNNbuddy shows a native approval prompt; any resulting navigation or write request is checked again.', {
        index: { type: 'integer', minimum: 0, maximum: MAX_BROWSER_CONTROL_INDEX },
      }, ['index']),
      functionTool('sandbox_fill', 'Request exact text in a numbered visible non-password, non-file control. CNNbuddy shows the exact text in a native approval prompt; the website can read it immediately.', {
        index: { type: 'integer', minimum: 0, maximum: MAX_BROWSER_CONTROL_INDEX },
        text: { type: 'string', maxLength: MAX_BROWSER_TEXT },
      }, ['index', 'text']),
      functionTool('sandbox_submit', 'Request submission of a numbered page form. File-upload forms are blocked; CNNbuddy asks before submission.', {
        formIndex: { type: 'integer', minimum: 0, maximum: MAX_BROWSER_FORM_INDEX },
      }, ['formIndex']),
    )
  }
  if (cnnPredictionAvailable) {
    tools.push(functionTool(
      'predict_with_current_cnn',
      'Request one local prediction using the CNNbuddy model and image explicitly selected by the user. CNNbuddy will ask before local inference and will warn if the prediction summary is sent to the selected chat provider.',
      {},
    ))
  }
  return tools.length ? tools : undefined
}

export type AgentToolDecision =
  | { kind: 'train_cnn'; dataset: string; epochs: number }
  | { kind: 'sandbox_navigate'; url: string }
  | { kind: 'sandbox_read_page' }
  | { kind: 'sandbox_list_controls' }
  | { kind: 'sandbox_click'; index: number }
  | { kind: 'sandbox_fill'; index: number; text: string }
  | { kind: 'sandbox_submit'; formIndex: number }
  | { kind: 'predict_with_current_cnn' }
  | { kind: 'unsupported'; toolName: string }
  | { kind: 'invalid'; error: string }

function boundedEpochs(value: unknown, fallback: number): number {
  const parsed = Number(value)
  const safe = Number.isFinite(parsed) ? Math.trunc(parsed) : Math.trunc(fallback)
  return Math.max(1, Math.min(10, safe || 1))
}

function parseObjectArguments(rawArgs: unknown): { values?: Record<string, unknown>; error?: string } {
  if (typeof rawArgs !== 'string') return { error: 'The tool request was not valid JSON.' }
  let args: unknown
  try { args = JSON.parse(rawArgs) } catch { return { error: 'The tool request was not valid JSON.' } }
  if (!args || typeof args !== 'object' || Array.isArray(args)) return { error: 'The tool request must be a JSON object.' }
  return { values: args as Record<string, unknown> }
}

function hasOnlyKeys(values: Record<string, unknown>, allowed: string[]): boolean {
  return Object.keys(values).every((key) => allowed.includes(key))
}

function boundedIndex(value: unknown, max: number): number | null {
  return Number.isInteger(value) && Number(value) >= 0 && Number(value) <= max ? Number(value) : null
}

/**
 * Provider tool calls are untrusted requests, never permission. Only exact
 * tool names exposed for the active skills are accepted; the Electron main
 * process still performs native confirmation and policy checks for each action.
 */
export function resolveAgentToolCall(
  call: AgentToolCallLike,
  fallbackDataset: string,
  fallbackEpochs: number,
  trainingEnabled: boolean,
  browserEnabled = false,
  cnnPredictionEnabled = false,
): AgentToolDecision {
  const rawName = call?.function?.name
  const toolName = typeof rawName === 'string' ? rawName.slice(0, 100) : ''
  const trainingTool = toolName === 'train_cnn'
  const browserTool = toolName.startsWith('sandbox_')
  const predictTool = toolName === 'predict_with_current_cnn'
  if ((!trainingTool || !trainingEnabled) && (!browserTool || !browserEnabled) && (!predictTool || !cnnPredictionEnabled)) {
    return { kind: 'unsupported', toolName }
  }
  const parsed = parseObjectArguments(call?.function?.arguments)
  if (!parsed.values) return { kind: 'invalid', error: parsed.error || 'The tool request was not valid JSON.' }
  const values = parsed.values

  if (trainingTool) {
    if (!hasOnlyKeys(values, ['dataset', 'epochs'])) return { kind: 'invalid', error: 'The training request included unsupported fields.' }
    const requestedDataset = typeof values.dataset === 'string' ? values.dataset.trim().slice(0, 120) : ''
    const dataset = requestedDataset || fallbackDataset
    if (typeof dataset !== 'string' || !dataset.trim()) return { kind: 'invalid', error: 'Choose a dataset in CNNbuddy before training.' }
    return { kind: 'train_cnn', dataset, epochs: boundedEpochs(values.epochs, fallbackEpochs) }
  }

  if (toolName === 'sandbox_navigate') {
    if (!hasOnlyKeys(values, ['url']) || typeof values.url !== 'string' || !values.url.trim() || values.url.length > MAX_BROWSER_URL) {
      return { kind: 'invalid', error: 'The browser navigation request needs one HTTPS address up to 2,048 characters.' }
    }
    return { kind: 'sandbox_navigate', url: values.url.trim() }
  }
  if (toolName === 'sandbox_read_page' || toolName === 'sandbox_list_controls') {
    if (Object.keys(values).length !== 0) return { kind: 'invalid', error: 'This browser read tool does not accept arguments.' }
    return { kind: toolName }
  }
  if (toolName === 'sandbox_click' || toolName === 'sandbox_fill') {
    const allowed = toolName === 'sandbox_click' ? ['index'] : ['index', 'text']
    if (!hasOnlyKeys(values, allowed)) return { kind: 'invalid', error: 'The browser control request included unsupported fields.' }
    const index = boundedIndex(values.index, MAX_BROWSER_CONTROL_INDEX)
    if (index === null) return { kind: 'invalid', error: 'Choose a visible browser control index from 0 to 79.' }
    if (toolName === 'sandbox_click') return { kind: 'sandbox_click', index }
    if (typeof values.text !== 'string' || values.text.length > MAX_BROWSER_TEXT || values.text.includes('\0')) {
      return { kind: 'invalid', error: 'Browser text entry is limited to 1,000 characters.' }
    }
    return { kind: 'sandbox_fill', index, text: values.text }
  }
  if (toolName === 'sandbox_submit') {
    if (!hasOnlyKeys(values, ['formIndex'])) return { kind: 'invalid', error: 'The browser form request included unsupported fields.' }
    const formIndex = boundedIndex(values.formIndex, MAX_BROWSER_FORM_INDEX)
    if (formIndex === null) return { kind: 'invalid', error: 'Choose a visible browser form index from 0 to 19.' }
    return { kind: 'sandbox_submit', formIndex }
  }
  if (predictTool) {
    if (Object.keys(values).length !== 0) return { kind: 'invalid', error: 'The CNN prediction tool uses only the model and image selected by the user.' }
    return { kind: 'predict_with_current_cnn' }
  }
  return { kind: 'unsupported', toolName }
}
