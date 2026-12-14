// Wire serialization for chat messages sent to OpenAI-compatible providers.
// Providers require: tool messages carry `tool_call_id`, assistant messages
// that issued tool calls must echo them back. Extracted so it can be bundled
// and exercised with plain node against a strict mock provider.

export interface ChatMessage {
  role: 'user' | 'assistant' | 'tool'
  content: string
  toolCallId?: string
  name?: string
  tool_calls?: { id: string; type: string; function: { name: string; arguments: string } }[]
}

export const MAX_AGENT_PROVIDER_HOPS = 3

export function mustRefuseToolCallsAtHop(hop: number, toolCallCount: number): boolean {
  return Number.isInteger(hop) && Number.isInteger(toolCallCount)
    && hop >= MAX_AGENT_PROVIDER_HOPS - 1 && toolCallCount > 0
}

export function toWireMessages(msgs: ChatMessage[]) {
  return msgs.map((m) => {
    if (m.role === 'tool') return { role: 'tool', tool_call_id: m.toolCallId, name: m.name, content: m.content }
    if (m.role === 'assistant' && m.tool_calls) return { role: 'assistant', content: m.content ?? '', tool_calls: m.tool_calls }
    return { role: m.role, content: m.content }
  })
}
