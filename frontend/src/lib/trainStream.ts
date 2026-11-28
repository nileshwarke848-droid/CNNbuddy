// Minimal NDJSON consumer used by the Agent Studio to run a training job
// when the user's agent calls the train_cnn tool. App.tsx keeps its own
// richer UI-bound reader; this one just resolves with the final metrics.
import { LayerNode, TrainSettings } from './types'

export interface TrainOutcome {
  ok: boolean
  accuracy?: number
  valAccuracy?: number
  epochs?: number
  log: string[]
  error?: string
}

export async function trainAndCollect(
  layers: LayerNode[],
  settings: TrainSettings,
  onLine?: (line: string) => void,
): Promise<TrainOutcome> {
  const res = await fetch('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ layers, settings }),
  })
  if (!res.ok || !res.body) return { ok: false, log: [], error: `Backend error ${res.status}` }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  const log: string[] = []
  let accuracy: number | undefined
  let valAccuracy: number | undefined
  let sawError: string | undefined

  const handleLine = (line: string) => {
    if (!line.trim()) return
    try {
      const data = JSON.parse(line)
      if (data.type === 'log') {
        log.push(data.message)
        onLine?.(data.message)
      } else if (data.type === 'epoch') {
        valAccuracy = data.point.valAccuracy
        accuracy = data.point.accuracy
        onLine?.(`Epoch ${data.point.epoch} — acc ${(data.point.accuracy * 100).toFixed(0)}% · val ${(data.point.valAccuracy * 100).toFixed(0)}%`)
      } else if (data.type === 'done') {
        accuracy = data.accuracy
      } else if (data.type === 'error') {
        sawError = data.message
        log.push(`Error: ${data.message}`)
      }
    } catch { /* partial line, buffer handles it */ }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n')
    buffer = parts.pop() ?? ''
    for (const line of parts) handleLine(line)
  }
  buffer += decoder.decode()
  if (buffer.trim()) handleLine(buffer)

  if (sawError) return { ok: false, log, error: sawError, accuracy, valAccuracy }
  return { ok: true, accuracy, valAccuracy, epochs: settings.epochs, log }
}
