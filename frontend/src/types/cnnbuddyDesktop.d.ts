export {}

declare global {
  interface CnnbuddyWorkspaceFile {
    path: string
    sizeBytes: number
  }

  interface CnnbuddyWorkspaceUndoEntry {
    id: string
    path: string
    createdAt: string
  }

  interface CnnbuddyWorkspaceFolder {
    name: string
    path: string
    files: CnnbuddyWorkspaceFile[]
    undoHistory: CnnbuddyWorkspaceUndoEntry[]
  }

  interface CnnbuddyWorkspaceReadResult {
    path: string
    content: string
    hash: string
    sizeBytes: number
  }

  interface CnnbuddyWorkspaceChangeResult {
    changed: boolean
    cancelled?: boolean
    reason?: string
    path?: string
    hash?: string
    undoId?: string
  }

  interface CnnbuddyBrowserStatus {
    active: boolean
    url: string
    title: string
    temporaryProfile?: boolean
    navigationCancelled?: boolean
  }

  interface CnnbuddyBrowserPage {
    url: string
    title: string
    text: string
    untrustedPageContent: true
  }

  interface CnnbuddyBrowserAgentPage extends CnnbuddyBrowserPage {
    note: string
  }

  interface CnnbuddyBrowserControl {
    index: number
    tag: string
    type: string
    label: string
    href: string
    disabled: boolean
  }

  interface CnnbuddyBrowserForm {
    index: number
    label: string
    action: string
    method: string
    fields: number
    hasFileInput: boolean
  }

  interface CnnbuddyBrowserAgentControls {
    url: string
    title: string
    text: string
    controls: CnnbuddyBrowserControl[]
    forms: CnnbuddyBrowserForm[]
    untrustedPageContent: true
  }

  interface CnnbuddyCommandRequest {
    executable: string
    args: string[]
    workingDirectory?: string
  }

  interface CnnbuddyCommandResult {
    exitCode: number | null
    signal: string | null
    error: string | null
    canceled: boolean
    timedOut: boolean
    truncated: boolean
    output: string
  }

  interface Window {
    cnnbuddyDesktop?: {
      browser?: {
        open: (url: string) => Promise<CnnbuddyBrowserStatus>
        close: () => Promise<{ closed: boolean }>
        status: () => Promise<CnnbuddyBrowserStatus>
        navigate: (url: string) => Promise<CnnbuddyBrowserStatus>
        back: () => Promise<{ changed: boolean; approvalRequired?: boolean }>
        forward: () => Promise<{ changed: boolean; approvalRequired?: boolean }>
        inspect: () => Promise<CnnbuddyBrowserPage>
        inspectForAgent: (provider: 'openai' | 'local') => Promise<CnnbuddyBrowserAgentPage | { cancelled: true }>
        controlsForAgent: (provider: 'openai' | 'local') => Promise<CnnbuddyBrowserAgentControls | { cancelled: true }>
        click: (index: number) => Promise<{ clicked?: boolean; cancelled?: boolean; label?: string; untrustedPageContent?: boolean }>
        fill: (index: number, value: string) => Promise<{ filled?: boolean; cancelled?: boolean; label?: string }>
        submit: (formIndex: number) => Promise<{ submitted?: boolean; cancelled?: boolean; method?: string; action?: string }>
      }
      workspace?: {
        chooseFolder: () => Promise<CnnbuddyWorkspaceFolder | null>
        closeFolder: () => Promise<{ closed: boolean }>
        listFiles: () => Promise<CnnbuddyWorkspaceFile[]>
        listUndoHistory: () => Promise<CnnbuddyWorkspaceUndoEntry[]>
        readFile: (relativePath: string) => Promise<CnnbuddyWorkspaceReadResult>
        applyFileChange: (proposal: {
          relativePath: string
          content: string
          expectedHash: string
        }) => Promise<CnnbuddyWorkspaceChangeResult>
        undoFileChange: (undoId: string) => Promise<CnnbuddyWorkspaceChangeResult>
        runCommand: (request: CnnbuddyCommandRequest) => Promise<CnnbuddyCommandResult | { cancelled: true }>
        cancelCommand: () => Promise<{ cancelled: boolean }>
      }
    }
  }
}
