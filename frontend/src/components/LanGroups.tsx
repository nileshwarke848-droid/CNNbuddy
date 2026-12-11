import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { fileRisk, fileRiskWarning } from '../lib/fileSafety'

interface AutoSyncPeerStatus {
  url: string
  lastAttempt?: number
  lastSuccess?: number
  lastError?: string
  newMessages?: number
  filesSent?: number
  filesReceived?: number
}

interface Group {
  id: string
  name: string
  messageCount: number
  lastMessage: string
  peerId: string
  isOwner: boolean
  ownerSupported: boolean
  generation: number
  retentionSeconds: number
  autoSync: {
    enabled: boolean
    peerUrls: string[]
    intervalSeconds: number
    maxPeers?: number
    lastSuccess?: number
    lastError?: string
    peers?: AutoSyncPeerStatus[]
  }
  members: string[]
  revokedPeers: string[]
}
interface Attachment {
  fileId: string
  name: string
  size: number
}
interface SharedFile extends Attachment {
  complete: boolean
  author: string
}
interface Message {
  author: string
  username?: string
  mine: boolean
  text: string
  timestamp: number
  seq: number
  attachment?: Attachment
}
interface IdentityStatus {
  exists: boolean
  username: string | null
  peerId: string
}
interface CapabilityCaps {
  gpu: boolean
  compute: boolean
  label: boolean
}
interface ComputeJob {
  jobId: string; kind: string; fileId: string; taskCount: number
  claimed: number; unclaimed: number; by: string; seq: number
}
interface JobDetail {
  jobId: string; taskCount: number; claimed: number; unclaimed: number
  duplicateClaims: number
  tasks: Array<{ taskId: number; username: string; outputHash: string } | null>
}
interface EffortRow {
  peerId: string; username?: string | null
  jobs: number; tasksWon: number; claims: number; banned?: boolean
}
interface TrainingRun {
  runId: string; title: string
  head: string | null; headRound: number | null
  ok: boolean; reasons: string[]; refused: number
  by: string; seq: number
}
interface ChainRow {
  round: number; checkpointId: string; weightsHash: string
  metrics: Record<string, number>; author: string
  username?: string; reason?: string
}
interface VerdictRow {
  checkpointId: string; verdict: string; check: string
  detail: string; username?: string
}
interface CloseRow { round: number; stragglers: string[]; username?: string }
interface RunDetail {
  runId: string; head: string | null; headRound: number | null
  canonical: ChainRow[]; orphans: ChainRow[]; broken: ChainRow[]
  refused: ChainRow[]; ok: boolean; reasons: string[]
  closedRounds: number[]
  verdicts: VerdictRow[]; closes: CloseRow[]
}
interface AdapterArtifact {
  artifactId: string; parent: string; rank: number; alpha: number
  steps: number; weightsHash: string; metrics: Record<string, number>
  author: string; username?: string; seq: number
}
interface MergePlanRow {
  artifactId: string; parent: string; rank: number; weightsHash: string
  author: string; username?: string
}
interface MergeRecord {
  mergeId: string; round: number; inputs: string[]
  outputWeightsHash: string; username?: string
}
const LORA_GENESIS = '0'.repeat(64)
interface DatasetHealth {
  pin?: { ok?: boolean; reason?: string }
  files?: number
  consent?: { consented?: number; missing?: string[] }
  chunks?: { incomplete?: string[] }
  flags?: { open?: number }
  labels?: { tasks?: number; voted?: number }
  warnings?: string[]
  tips?: string[]
  health?: Array<{ kind: string; name?: string; ok?: boolean; summary?: string }>
}
interface DatasetScore {
  username?: string; peerId: string
  files: number; consents: number; tasks: number; votes: number
  score: number; flags: number; banned?: boolean
}
interface DatasetFlag {
  fileId: string; open: number
  flags: Array<{ by: string; reason: string; at?: number }>
}
interface Announcement {
  peerId: string
  username: string
  caps: Partial<CapabilityCaps>
  detail: string
  at: number | null
}
interface NearbyPeer {
  peerId: string
  address: string
  peerUrl: string
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatWhen(seconds?: number) {
  return seconds ? new Date(seconds * 1000).toLocaleString() : 'not yet'
}

// Unread counts and the alert preference live only in this browser profile on this computer.
const SEEN_KEY = 'cnnbuddy.lan.seenCounts.v1'
const ALERTS_KEY = 'cnnbuddy.lan.desktopAlerts.v1'
const FALLBACK_MAX_PEERS = 10
const REFRESH_MS = 60_000

function readSeenCounts(): Record<string, number> {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(SEEN_KEY) || '{}') as Record<string, unknown>
    const clean: Record<string, number> = {}
    for (const [key, value] of Object.entries(parsed || {})) {
      if (typeof value === 'number' && Number.isFinite(value) && value >= 0) clean[key] = Math.floor(value)
    }
    return clean
  } catch { return {} }
}

function writeSeenCounts(value: Record<string, number>) {
  try { window.localStorage.setItem(SEEN_KEY, JSON.stringify(value)) } catch { /* private browsing: counts simply reset */ }
}

function readAlertsEnabled(): boolean {
  try { return window.localStorage.getItem(ALERTS_KEY) === '1' } catch { return false }
}

function writeAlertsEnabled(value: boolean) {
  try { window.localStorage.setItem(ALERTS_KEY, value ? '1' : '0') } catch { /* ignore */ }
}

/** Desktop alerts are a convenience: they only fire when CNNbuddy is in the background. */
function notifyNewMessages(names: string[]) {
  try {
    if (!readAlertsEnabled()) return
    if (typeof document === 'undefined' || !document.hidden) return
    if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return
    const title = names.length === 1 ? `New messages in ${names[0]}` : `New messages in ${names.length} CNNbuddy groups`
    new Notification(title, { body: 'Open CNNbuddy to read them and sync with the other computers.', tag: 'cnnbuddy-lan-groups' })
  } catch { /* never break the screen over a notification */ }
}

export default function LanGroups() {
  const [enabled, setEnabled] = useState<boolean | null>(null)
  const [statusUnavailable, setStatusUnavailable] = useState(false)
  const [groups, setGroups] = useState<Group[]>([])
  const [activeId, setActiveId] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [sharedFiles, setSharedFiles] = useState<SharedFile[]>([])
  const [name, setName] = useState('My home group')
  const [inviteCode, setInviteCode] = useState('')
  const [createdCode, setCreatedCode] = useState('')
  const [createdCodeFor, setCreatedCodeFor] = useState('')
  const [peerUrl, setPeerUrl] = useState('')
  const [nearbyPeers, setNearbyPeers] = useState<NearbyPeer[]>([])
  const [text, setText] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [autoSyncEnabled, setAutoSyncEnabled] = useState(false)
  const [autoSyncInterval, setAutoSyncInterval] = useState(300)
  const [savedPeers, setSavedPeers] = useState<string[]>([])
  const [newPeer, setNewPeer] = useState('')
  const [search, setSearch] = useState('')
  const [identity, setIdentity] = useState<IdentityStatus | null>(null)
  const [newUsername, setNewUsername] = useState('')
  const [blocked, setBlocked] = useState<string[]>([])
  const [capsForm, setCapsForm] = useState<CapabilityCaps>({ gpu: false, compute: false, label: false })
  const [capsDetail, setCapsDetail] = useState('')
  const [announcements, setAnnouncements] = useState<Announcement[]>([])
  const [dataset, setDataset] = useState<DatasetHealth | null>(null)
  const [scores, setScores] = useState<DatasetScore[]>([])
  const [datasetFlags, setDatasetFlags] = useState<DatasetFlag[]>([])
  const [contributeLicense, setContributeLicense] = useState('MIT')
  const [contributePurpose, setContributePurpose] = useState('training')
  const [flagTarget, setFlagTarget] = useState('')
  const [flagReason, setFlagReason] = useState('')
  const [computeJobs, setComputeJobs] = useState<ComputeJob[]>([])
  const [computeEffort, setComputeEffort] = useState<EffortRow[]>([])
  const [jobFileId, setJobFileId] = useState('')
  const [jobTaskCount, setJobTaskCount] = useState('4')
  const [workerConsent, setWorkerConsent] = useState(false)
  const [taskDetail, setTaskDetail] = useState<Record<string, JobDetail>>({})
  const [trainingRuns, setTrainingRuns] = useState<TrainingRun[]>([])
  const [runDetail, setRunDetail] = useState<Record<string, RunDetail>>({})
  const [activeRunId, setActiveRunId] = useState('')
  const [runTitle, setRunTitle] = useState('')
  const [runDataset, setRunDataset] = useState('')
  const [ckptForm, setCkptForm] = useState({ round: '0', weightsHash: '', loss: '', accuracy: '' })
  const [spotForm, setSpotForm] = useState({ checkpointId: '', loss: '', accuracy: '' })
  const [adapterArtifacts, setAdapterArtifacts] = useState<AdapterArtifact[]>([])
  const [mergePlan, setMergePlan] = useState<MergePlanRow[]>([])
  const [mergeRecords, setMergeRecords] = useState<MergeRecord[]>([])
  const [artForm, setArtForm] = useState({ parent: LORA_GENESIS, rank: '16', alpha: '8', steps: '500', weightsHash: '', loss: '', accuracy: '' })
  const [mergeForm, setMergeForm] = useState({ round: '0', outputWeightsHash: '' })
  const [unread, setUnread] = useState<Record<string, number>>({})
  const [alertsOn, setAlertsOn] = useState(false)
  const [alertsBlocked, setAlertsBlocked] = useState(false)
  const activeIdRef = useRef('')

  const request = async (url: string, init?: RequestInit) => {
    const response = await fetch(url, init)
    const data = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(data.detail || 'That action did not work. Please try again.')
    return data
  }

  const refreshGroups = useCallback(async () => {
    const data = await request('/api/lan-groups')
    const next: Group[] = data.groups || []
    setGroups(next)
    setActiveId((current) => next.some((group) => group.id === current) ? current : next[0]?.id || '')

    // Unread = messages this computer has not looked at yet. A group you are viewing
    // while CNNbuddy is visible counts as read, so the badge clears itself.
    const seen = readSeenCounts()
    const nextUnread: Record<string, number> = {}
    const arrived: string[] = []
    const visible = typeof document === 'undefined' ? true : !document.hidden
    const openGroupId = activeIdRef.current
    for (const group of next) {
      const stored = seen[group.id]
      const firstSight = typeof stored !== 'number'
      const previous = firstSight ? group.messageCount : stored
      const delta = group.messageCount - previous
      const reading = group.id === openGroupId && visible
      if (delta > 0 && !reading) {
        nextUnread[group.id] = Math.min(delta, 999)
        if (!firstSight) arrived.push(group.name)
      } else {
        seen[group.id] = group.messageCount
      }
    }
    writeSeenCounts(seen)
    setUnread(nextUnread)
    if (arrived.length) notifyNewMessages(arrived)
  }, [])

  const refreshMessages = useCallback(async (id: string) => {
    if (!id) { setMessages([]); return }
    const data = await request(`/api/lan-groups/${id}/messages`)
    setMessages(data.messages || [])
  }, [])

  const refreshFiles = useCallback(async (id: string) => {
    if (!id) { setSharedFiles([]); return }
    const data = await request(`/api/lan-files/${id}`)
    setSharedFiles(data.files || [])
  }, [])

  const refreshIdentity = useCallback(async () => {
    const data = await request('/api/identity')
    setIdentity(data as IdentityStatus)
  }, [])

  const refreshBlocked = useCallback(async (id: string) => {
    if (!id) { setBlocked([]); return }
    const data = await request(`/api/lan-groups/${id}/blocked`)
    setBlocked(data.blocked || [])
  }, [])

  const refreshCapabilities = useCallback(async (id: string) => {
    if (!id) { setAnnouncements([]); return }
    const data = await request(`/api/lan-groups/${id}/capabilities`)
    setAnnouncements(data.capabilities || [])
  }, [])

  const refreshDataset = useCallback(async (id: string) => {
    if (!id) { setDataset(null); return }
    const data = await request(`/api/lan-groups/${id}/dataset`)
    setDataset(data.dataset || null)
    setScores(data.scores || [])
    setDatasetFlags(data.flags || [])
  }, [])

  const refreshCompute = useCallback(async (id: string) => {
    if (!id) { setComputeJobs([]); setComputeEffort([]); return }
    const data = await request(`/api/lan-groups/${id}/compute/jobs`)
    setComputeJobs(data.jobs || [])
    setComputeEffort(data.effort || [])
  }, [])

  const refreshTrainingRuns = useCallback(async (id: string) => {
    if (!id) { setTrainingRuns([]); return }
    const data = await request(`/api/lan-groups/${id}/training-runs`)
    setTrainingRuns(data.runs || [])
  }, [])

  const refreshAdapters = useCallback(async (id: string) => {
    if (!id) { setAdapterArtifacts([]); setMergePlan([]); setMergeRecords([]); return }
    const data = await request(`/api/lan-groups/${id}/adapters`)
    setAdapterArtifacts(data.artifacts || [])
    setMergePlan(data.plan || [])
    setMergeRecords(data.merges || [])
  }, [])

  useEffect(() => {
    request('/api/lan-groups/status')
      .then(async (data) => {
        setEnabled(Boolean(data.enabled))
        if (data.enabled) {
          await refreshGroups()
          refreshIdentity().catch(() => setIdentity(null))
        }
      })
      .catch((error) => { setEnabled(false); setStatusUnavailable(true); setNotice(error.message) })
  }, [refreshGroups, refreshIdentity])

  useEffect(() => {
    if (!enabled || !activeId) return
    const refresh = () => {
      refreshMessages(activeId).catch((error) => setNotice(error.message))
      refreshFiles(activeId).catch((error) => setNotice(error.message))
      refreshBlocked(activeId).catch(() => setBlocked([]))
      refreshCapabilities(activeId).catch(() => setAnnouncements([]))
      refreshDataset(activeId).catch(() => setDataset(null))
      refreshCompute(activeId).catch(() => setComputeJobs([]))
      refreshTrainingRuns(activeId).catch(() => setTrainingRuns([]))
      refreshAdapters(activeId).catch(() => setAdapterArtifacts([]))
      refreshGroups().catch((error) => setNotice(error.message))
    }
    refresh()
    const timer = window.setInterval(refresh, REFRESH_MS)
    return () => window.clearInterval(timer)
  }, [enabled, activeId, refreshMessages, refreshFiles, refreshGroups])

  useEffect(() => { activeIdRef.current = activeId }, [activeId])

  useEffect(() => {
    const supported = typeof Notification !== 'undefined'
    setAlertsOn(readAlertsEnabled() && supported && Notification.permission === 'granted')
    setAlertsBlocked(supported && Notification.permission === 'denied')
  }, [])

  const activeGroup = groups.find((group) => group.id === activeId)
  const activeGroupId = activeGroup?.id

  // Switching to another group loads that group's saved settings into the form.
  // Deliberately keyed on the group id only, so the minute-by-minute refresh
  // never overwrites an address you are still typing.
  useEffect(() => {
    const peers = activeGroup?.autoSync?.peerUrls || []
    setPeerUrl(peers[0] || '')
    setSavedPeers(peers.slice())
    setNewPeer('')
    setSearch('')
    setAutoSyncEnabled(Boolean(activeGroup?.autoSync?.enabled))
    setAutoSyncInterval(activeGroup?.autoSync?.intervalSeconds || 300)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeGroupId])

  const run = async (action: () => Promise<void>) => {
    setBusy(true)
    setNotice('')
    try { await action() }
    catch (error) { setNotice(error instanceof Error ? error.message : 'Something went wrong.') }
    finally { setBusy(false) }
  }

  const create = () => run(async () => {
    const data = await request('/api/lan-groups/create', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }),
    })
    setCreatedCode(data.inviteCode)
    setCreatedCodeFor(data.id)
    await refreshGroups()
    setActiveId(data.id)
    setNotice('Group created. Share the invite code with the other computer.')
  })

  const join = () => run(async () => {
    const data = await request('/api/lan-groups/join', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inviteCode }),
    })
    setInviteCode('')
    setCreatedCode('')
    setCreatedCodeFor('')
    await refreshGroups()
    setActiveId(data.id)
    setNotice(data.updated
      ? `Updated “${data.name}” with the creator’s latest invite. You can now sync using the new group key.`
      : `Joined “${data.name}”. Now enter the other computer’s private-network address and sync.`)
  })

  const rotateInvite = () => run(async () => {
    if (!activeId || !window.confirm('Replace this group’s invite and shared key? Each computer you keep must enter the new code before syncing with the updated group. Until they update, two old-key computers may still sync with each other. Continue?')) return
    const data = await request(`/api/lan-groups/${activeId}/rotate-invite`, { method: 'POST' })
    setCreatedCode(data.inviteCode)
    setCreatedCodeFor(activeId)
    setNotice('A new invite is ready. Older codes can no longer sync with this updated group. Share it privately with every computer you want to keep, and update them promptly; old-key computers may still sync with each other until updated.')
    await refreshGroups()
  })

  const removeMember = (peerId: string) => run(async () => {
    if (!activeId || !window.confirm(`Remove computer ${peerId.slice(0, 12)}…? The group key will change. Each computer you keep must enter the new invite before syncing with the updated group; old-key computers may still sync with each other until updated. This cannot erase messages or secrets already copied to the removed computer. Continue?`)) return
    const data = await request(`/api/lan-groups/${activeId}/remove-member`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ peerId }),
    })
    setCreatedCode(data.inviteCode)
    setCreatedCodeFor(activeId)
    await refreshGroups()
    await refreshMessages(activeId)
    setNotice('Computer removed from this computer’s current group. Give the new invite only to computers you want to keep, and update them promptly; old-key computers may still sync among themselves until updated. Previously copied messages cannot be recalled.')
  })

  const setRetention = (seconds: number) => run(async () => {
    if (!activeId) return
    await request(`/api/lan-groups/${activeId}/retention`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ seconds }),
    })
    await refreshGroups()
    await refreshMessages(activeId)
    setNotice(seconds ? 'This PC now removes message text and associated file chunks older than 24 hours from its active app data. Other group members keep any copies they received.' : 'This PC now keeps group history permanently in encrypted local storage.')
  })

  const send = () => run(async () => {
    if (!activeId) return
    await request(`/api/lan-groups/${activeId}/messages`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }),
    })
    setText('')
    await refreshMessages(activeId)
    await refreshGroups()
  })

  const shareFile = (file: File | undefined) => {
    if (!file || !activeId) return
    const warning = fileRiskWarning(file.name)
    if (warning && !window.confirm(`“${file.name}” — ${warning}\n\nEveryone in this group can receive and open it. CNNbuddy does not scan files for viruses or malware, so only share files from people you trust. Share it anyway?`)) return
    void run(async () => {
      const form = new FormData()
      form.append('file', file)
      const data = await request(`/api/lan-files/${activeId}`, { method: 'POST', body: form })
      await refreshMessages(activeId)
      await refreshFiles(activeId)
      await refreshGroups()
      setNotice(`Added “${data.file.name}” to this computer and signed its file receipt into the group feed. Press Sync messages, then Sync shared files on other computers.${warning ? ` Remember: ${warning}` : ''}`)
    })
  }

  const syncFiles = () => run(async () => {
    if (!activeId || !peerUrl.trim()) return
    const result = await request(`/api/lan-groups/${activeId}/files/sync`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ peerUrl }),
    })
    await refreshFiles(activeId)
    setNotice(`File sync complete: sent ${result.filesSent} file(s), received ${result.filesReceived} file(s). SHA-256 checks passed for completed files.`)
  })

  const discover = () => run(async () => {
    setNearbyPeers([])
    const data = await request('/api/lan-groups/discover', { method: 'POST' })
    const peers: NearbyPeer[] = data.peers || []
    setNearbyPeers(peers)
    setNotice(peers.length ? `Found ${peers.length} CNNbuddy computer${peers.length === 1 ? '' : 's'} on this network. Choose one to sync now, or save it as a trusted address for automatic sync.` : 'No other computers answered. Check that LAN groups are on and CNNbuddy is running on the same network.')
  })

  const sync = () => run(async () => {
    if (!activeId) return
    const result = await request(`/api/lan-groups/${activeId}/sync`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ peerUrl }),
    })
    await refreshMessages(activeId)
    await refreshGroups()
    setNotice(`Sync complete: ${result.received} new message${result.received === 1 ? '' : 's'} received.`)
  })

  const maxPeers = activeGroup?.autoSync?.maxPeers || FALLBACK_MAX_PEERS
  const peerStatuses = activeGroup?.autoSync?.peers || []
  const settingsChanged = (activeGroup?.autoSync?.peerUrls || []).join('\n') !== savedPeers.join('\n')
    || Boolean(activeGroup?.autoSync?.enabled) !== autoSyncEnabled
    || (activeGroup?.autoSync?.intervalSeconds || 300) !== autoSyncInterval

  const addSavedPeer = (raw: string) => {
    const value = raw.trim()
    if (!value) return
    if (!/^https?:\/\//i.test(value)) {
      setNotice('Enter a full address, such as http://192.168.1.42:8000 or https://peer.example.com')
      return
    }
    if (savedPeers.some((item) => item.toLowerCase() === value.toLowerCase())) {
      setNotice('That address is already in your trusted list.')
      return
    }
    if (savedPeers.length >= maxPeers) {
      setNotice(`CNNbuddy saves at most ${maxPeers} trusted addresses for automatic sync. Remove one first.`)
      return
    }
    setSavedPeers([...savedPeers, value])
    setNewPeer('')
    setNotice(`Added ${value} to the list. Press “Save automatic sync” to store it on this computer.`)
  }

  const removeSavedPeer = (value: string) => {
    setSavedPeers(savedPeers.filter((item) => item !== value))
    setNotice('Removed from the list. Press “Save automatic sync” to store that change.')
  }

  const saveAutoSync = () => run(async () => {
    if (!activeId) return
    const peers = savedPeers.map((item) => item.trim()).filter(Boolean)
    if (autoSyncEnabled && peers.length === 0) {
      setNotice('Add at least one trusted peer address before turning automatic sync on.')
      return
    }
    const result = await request(`/api/lan-groups/${activeId}/auto-sync`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: autoSyncEnabled, peerUrls: peers, intervalSeconds: autoSyncInterval }),
    })
    setSavedPeers(result.peerUrls || [])
    await refreshGroups()
    setNotice(result.enabled
      ? `Automatic sync is on for ${result.peerUrls.length} trusted peer${result.peerUrls.length === 1 ? '' : 's'}, about every ${intervalLabel(autoSyncInterval)}. This computer must stay running and connected.`
      : 'Automatic sync is off. Your trusted addresses are still saved, and manual sync still works.')
  })

  const markRead = () => {
    const group = groups.find((item) => item.id === activeId)
    if (!group) return
    const seen = readSeenCounts()
    seen[group.id] = group.messageCount
    writeSeenCounts(seen)
    setUnread((current) => {
      if (!current[group.id]) return current
      const next = { ...current }
      delete next[group.id]
      return next
    })
  }

  const toggleAlerts = async () => {
    if (alertsOn) {
      setAlertsOn(false)
      writeAlertsEnabled(false)
      setNotice('Desktop alerts are off. Unread counts still appear next to each group.')
      return
    }
    if (typeof Notification === 'undefined') {
      setNotice('This browser does not offer desktop alerts. Unread counts still appear next to each group.')
      return
    }
    try {
      const permission = Notification.permission === 'granted' ? 'granted' : await Notification.requestPermission()
      if (permission === 'granted') {
        setAlertsOn(true)
        writeAlertsEnabled(true)
        setNotice('Desktop alerts are on. They appear only while CNNbuddy is in the background.')
      } else {
        setAlertsBlocked(permission === 'denied')
        setNotice('Alerts were not allowed, so they stay off. Unread counts still appear next to each group.')
      }
    } catch {
      setAlertsBlocked(true)
      setNotice('Alerts could not be turned on here. Unread counts still appear next to each group.')
    }
  }

  const copyCode = async () => {
    try {
      await navigator.clipboard.writeText(createdCode)
      setNotice('Invite code copied. Send it privately to people you trust.')
    } catch { setNotice('Select and copy the invite code below. Keep it private; it lets someone join this group.') }
  }

  const senderLabel = (message: Message) =>
    message.mine ? 'You'
      : message.username && message.username !== message.author ? `@${message.username}`
        : `Computer ${message.author.slice(0, 8)}`

  const chooseUsername = () => run(async () => {
    const data = await request('/api/identity', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: newUsername.trim() }),
    })
    await refreshIdentity()
    setNewUsername('')
    setNotice(`You now speak as @${data.username} in every group on this computer.`)
  })

  const blockAuthor = (message: Message) => {
    const label = senderLabel(message)
    if (!window.confirm(`Hide all messages from ${label} on THIS computer only? Other members will still see them; ${label} is not told.`)) return
    void run(async () => {
      await request(`/api/lan-groups/${activeId}/block`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ peerId: message.author }),
      })
      await Promise.all([refreshBlocked(activeId), refreshMessages(activeId)])
      setNotice(`${label} is blocked on this computer. Undo it from the blocked bar above the messages.`)
    })
  }

  const unblockAuthor = (peerId: string) => run(async () => {
    await request(`/api/lan-groups/${activeId}/unblock`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ peerId }),
    })
    await Promise.all([refreshBlocked(activeId), refreshMessages(activeId)])
    setNotice(`Unblocked ${peerId.slice(0, 8)}… on this computer.`)
  })

  const reportAuthor = (message: Message) => {
    const reason = window.prompt(`Report ${senderLabel(message)} to this group's moderators. Why? (optional)`)
    if (reason === null) return
    void run(async () => {
      await request(`/api/lan-groups/${activeId}/report`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ peerId: message.author, reason: reason.trim() }),
      })
      setNotice("Report sent. It's a signed note only moderators can read — it hides nothing by itself.")
    })
  }

  const saveCapabilities = () => run(async () => {
    await request(`/api/lan-groups/${activeId}/capabilities`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...capsForm, detail: capsDetail.trim() }),
    })
    await refreshCapabilities(activeId)
    setNotice('Announced to this group. Every member sees it once the feed syncs.')
  })

  const shareContribution = (file: File | undefined) => {
    if (!file || !activeId) return
    void run(async () => {
      const form = new FormData()
      form.append('file', file)
      form.append('license', contributeLicense)
      form.append('purpose', contributePurpose)
      await request(`/api/lan-groups/${activeId}/dataset/contribute`, { method: 'POST', body: form })
      await refreshDataset(activeId)
      setNotice(`“${file.name}” contributed with ${contributeLicense} consent (${contributePurpose}). The signed consent travels with the file receipt; sync messages so every computer counts it the same way.`)
    })
  }

  const verifyDataset = () => run(async () => {
    await refreshDataset(activeId)
    setNotice('Re-hashed every byte of the manifest against the signed receipts on this computer.')
  })

  const writeDatasetCopies = () => run(async () => {
    const data = await request(`/api/lan-groups/${activeId}/dataset/materialize`, { method: 'POST' })
    setNotice(`Wrote ${data.materialized?.files ?? 0} hash-verified local copy file(s). CSVs also land in the app's csv folder so the dataset tooling reads them.`)
  })

  const raiseDispute = () => run(async () => {
    await request(`/api/lan-groups/${activeId}/dataset/flag`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fileId: flagTarget.trim(), reason: flagReason.trim() }),
    })
    setFlagReason('')
    await refreshDataset(activeId)
    setNotice('Dispute raised. It stays open until a moderator dismisses it; the feed is never rewritten.')
  })

  const resolveDispute = (action: 'dismiss' | 'uphold') => run(async () => {
    const confirmText = action === 'dismiss'
      ? 'Dismiss this dispute? The signed dismissal clears earlier flags on this file; any flag raised later reopens it.'
      : 'Record uphold? Uphold keeps the dispute open — it never clears flags.'
    if (!window.confirm(confirmText)) return
    await request(`/api/lan-groups/${activeId}/dataset/resolve`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fileId: flagTarget.trim(), action }),
    })
    await refreshDataset(activeId)
    setNotice(action === 'dismiss' ? 'Dismissed — the signed dismiss record is in the feed.' : 'Uphold recorded; the dispute stays open.')
  })

  const submitComputeJob = () => run(async () => {
    const count = Math.max(1, Math.min(1000, Number(jobTaskCount) || 0))
    if (!jobFileId || !count) { setNotice('Choose a shared file and a task count between 1 and 1000.'); return }
    const data = await request(`/api/lan-groups/${activeId}/compute/jobs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fileId: jobFileId, taskCount: count }),
    })
    setNotice(`Job posted: ${data.job.taskCount} signed task(s) over that file. Any member with a verified copy can run them; the first claim on each task pays once.`)
    await refreshCompute(activeId)
  })

  const toggleJobDetail = (jobId: string) => run(async () => {
    if (taskDetail[jobId]) {
      setTaskDetail((previous) => { const next = { ...previous }; delete next[jobId]; return next })
      return
    }
    const data = await request(`/api/lan-groups/${activeId}/compute/jobs/${jobId}`)
    setTaskDetail((previous) => ({ ...previous, [jobId]: data.job }))
  })

  const runTasks = () => run(async () => {
    if (!workerConsent) { setNotice('Switch on worker consent first — this computer only runs tasks you agree to, while it is idle.'); return }
    const claimData = await request(`/api/lan-groups/${activeId}/compute/claim`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ consent: true, maxTasks: 25 }),
    })
    const claim = claimData.claim
    if (!claim.eligible) { setNotice(claim.reason || 'This computer is not offering work right now.'); return }
    if (claim.missingFiles && claim.missingFiles.length > 0) {
      setNotice(`${claim.missingFiles.length} job file(s) have no complete verified copy on this computer — press “Sync shared files” first. Nothing was guessed.`)
      return
    }
    if (!claim.tasks || claim.tasks.length === 0) {
      setNotice('No unclaimed tasks right now — the group has run everything, or another computer got there first.')
      await refreshCompute(activeId)
      return
    }
    const executed = await request(`/api/lan-groups/${activeId}/compute/execute`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tasks: claim.tasks }),
    })
    setNotice(`Ran ${executed.result.posted} task(s) in ${executed.result.batches} signed batch(es) — real byte-range hashes from this computer's verified copy. Every member recomputes the same tally.`)
    await refreshCompute(activeId)
  })

  const loadRunDetail = async (runId: string) => {
    const data = await request(`/api/lan-groups/${activeId}/training-runs/${runId}`)
    setRunDetail((previous) => ({
      ...previous,
      [runId]: { ...(data.state as Omit<RunDetail, 'runId' | 'verdicts' | 'closes'>), runId,
                 verdicts: data.verdicts || [], closes: data.closes || [] },
    }))
  }

  const startTrainingRun = () => run(async () => {
    const spec: Record<string, string> = {}
    if (runDataset.trim()) spec.dataset = runDataset.trim()
    const data = await request(`/api/lan-groups/${activeId}/training-runs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: runTitle.trim(), spec }),
    })
    setNotice(`Run “${data.run.title}” posted. Round 0 waits for a spot-check from someone other than its submitter before the next round can build on it.`)
    setRunTitle(''); setRunDataset('')
    await refreshTrainingRuns(activeId)
  })

  const toggleRunDetail = (runId: string) => run(async () => {
    if (runDetail[runId]) {
      setRunDetail((previous) => { const next = { ...previous }; delete next[runId]; return next })
      if (activeRunId === runId) setActiveRunId('')
      return
    }
    await loadRunDetail(runId)
    setActiveRunId(runId)
    setCkptForm((previous) => ({ ...previous, round: String((runDetail[runId]?.headRound ?? -1) + 1) }))
    setSpotForm({ checkpointId: '', loss: '', accuracy: '' })
  })

  const postCheckpointNow = () => run(async () => {
    if (!activeRunId) return
    const metrics: Record<string, number> = {}
    if (ckptForm.loss.trim()) metrics.loss = Number(ckptForm.loss)
    if (ckptForm.accuracy.trim()) metrics.accuracy = Number(ckptForm.accuracy)
    if (Object.keys(metrics).length === 0 || Object.values(metrics).some((value) => !Number.isFinite(value))) {
      setNotice('Declare at least one finite metric — loss and/or accuracy.')
      return
    }
    const data = await request(`/api/lan-groups/${activeId}/training-runs/${activeRunId}/checkpoint`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ round: Number(ckptForm.round) || 0, weightsHash: ckptForm.weightsHash.trim(), metrics }),
    })
    setNotice(`Checkpoint round ${data.checkpoint.round} linked onto the chain (${data.checkpoint.checkpointId.slice(0, 12)}…). Another member must spot-check it before the next round can build on it.`)
    await refreshTrainingRuns(activeId)
    await loadRunDetail(activeRunId)
  })

  const runSpotCheck = () => run(async () => {
    if (!activeRunId || !spotForm.checkpointId) { setNotice('Choose a checkpoint to spot-check.'); return }
    const measured: Record<string, number> = {}
    if (spotForm.loss.trim()) measured.loss = Number(spotForm.loss)
    if (spotForm.accuracy.trim()) measured.accuracy = Number(spotForm.accuracy)
    const data = await request(`/api/lan-groups/${activeId}/training-runs/${activeRunId}/spot-check`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpointId: spotForm.checkpointId, measured }),
    })
    setNotice(data.verdict.verdict === 'accept'
      ? `Accepted — ${data.verdict.detail}`
      : `Refused (${data.verdict.check}): ${data.verdict.detail}`)
    await refreshTrainingRuns(activeId)
    await loadRunDetail(activeRunId)
  })

  const closeNextRound = () => run(async () => {
    const detail = activeRunId ? runDetail[activeRunId] : null
    if (!detail) return
    const next = (detail.headRound ?? -1) + 1
    const data = await request(`/api/lan-groups/${activeId}/training-runs/${activeRunId}/close`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ round: next }),
    })
    setNotice(`Round ${data.closed.round} closed with ${data.closed.stragglerCount} straggler(s) named — the chain may skip it. Late arrivals become stale orphans, never the chain.`)
    await refreshTrainingRuns(activeId)
    await loadRunDetail(activeRunId)
  })

  const postAdapter = () => run(async () => {
    const metrics: Record<string, number> = {}
    if (artForm.loss.trim()) metrics.loss = Number(artForm.loss)
    if (artForm.accuracy.trim()) metrics.accuracy = Number(artForm.accuracy)
    const data = await request(`/api/lan-groups/${activeId}/adapters`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        parent: artForm.parent, rank: Number(artForm.rank) || 16,
        alpha: Number(artForm.alpha) || 8, steps: Number(artForm.steps) || 1,
        weightsHash: artForm.weightsHash.trim(), metrics,
      }),
    })
    setNotice(`Adapter artifact posted (${data.artifact.artifactId.slice(0, 12)}…). It gossips with the feed — every member's latest un-merged artifact enters the same merge plan everywhere.`)
    setArtForm({ ...artForm, weightsHash: '', loss: '', accuracy: '' })
    await refreshAdapters(activeId)
  })

  const pinMerge = () => run(async () => {
    const data = await request(`/api/lan-groups/${activeId}/adapters/merge`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ round: Number(mergeForm.round) || 0, outputWeightsHash: mergeForm.outputWeightsHash.trim() }),
    })
    setNotice(`Merge round ${data.merge.round} pinned over ${data.merge.coverage} artifact(s) — sorted inputs and the output hash are signed; every member recomputes the same plan and can re-run the merge to verify the hash.`)
    setMergeForm({ round: String((Number(mergeForm.round) || 0) + 1), outputWeightsHash: '' })
    await refreshAdapters(activeId)
  })

  const flagLabels: Record<keyof CapabilityCaps, string> = {
    gpu: 'I have a GPU',
    compute: 'I need compute',
    label: 'I can label data',
  }

  const query = search.trim().toLowerCase()
  const visibleMessages = useMemo(() => {
    if (!query) return messages
    return messages.filter((message) => {
      const who = senderLabel(message).toLowerCase()
      return (message.text || '').toLowerCase().includes(query) || who.includes(query)
    })
  }, [messages, query])

  return (
    <div className="view-scroll">
      <div className="view-inner lan-groups">
        <div className="view-hero">
          <h1>Home computer groups <span className="pro-badge">LAN</span></h1>
          <p>Share messages and files directly with trusted CNNbuddy peers on your LAN or over the Internet using HTTPS. There is no built-in relay, so Internet peers need a publicly reachable HTTPS address.</p>
        </div>

        <div className="lan-safety panel">
          <strong>Before you start</strong>
          <p>Messages and local group settings are encrypted in app storage; on Windows, the storage key is protected with Windows DPAPI. On other systems, the key file is restricted to your OS account. File chunks are encrypted on disk and during transfer, and signed hash checks catch changes. Your IP address and transfer size remain visible. Keep the CNNbuddy data folder and OS account protected; disk/OS backups may retain older copies. Files are limited to 128 MiB each. Public Internet peers require HTTPS with a valid certificate; private LAN IPs may use HTTP because the shared group key still encrypts the payload. Keep invite codes private and share only with trusted people. Removing a member cannot recall data already copied.</p>
        </div>

        {enabled === false && !statusUnavailable && (
          <section className="panel lan-enable">
            <h2>Turn on this optional feature</h2>
            <p>It starts off, so other computers cannot join without you choosing to enable it. Restart CNNbuddy using the matching command:</p>
            <label>Mac or Linux</label>
            <pre>CNNBUDDY_LAN_GROUPS=1 ./start.sh</pre>
            <label>Windows Command Prompt</label>
            <pre>set CNNBUDDY_LAN_GROUPS=1 &amp;&amp; start.bat</pre>
            <p className="hint">Do this on every computer. If your firewall asks, allow UDP port 39572 for finding computers and TCP port 8000 for syncing, on private networks only.</p>
          </section>
        )}
        {statusUnavailable && <div className="panel lan-enable"><h2>Connect to CNNbuddy first</h2><p>The local Python engine is not responding. Start CNNbuddy with its normal start command, then return here.</p></div>}

        {enabled && (
          <div className="lan-columns">
            <div className="lan-left">
              <section className="panel">
                <h2>Your username</h2>
                {identity?.exists ? (
                  <p className="hint">You speak as <strong>@{identity.username}</strong> — a name signed by this computer's own key. Every group on this computer shows it instead of a machine id. There is no phone number and no email.</p>
                ) : (
                  <>
                    <p className="hint">Pick a username (3–24 letters or numbers, with _ - . allowed). It becomes this computer's account: messages are signed by the same key, so the name can never be faked. Choose it before creating or joining groups.</p>
                    <div className="lan-form-row">
                      <input aria-label="Username" value={newUsername} maxLength={24} onChange={(event) => setNewUsername(event.target.value)} placeholder="username" />
                      <button className="home-cta primary" disabled={busy || newUsername.trim().length < 3} onClick={chooseUsername}>Use this name</button>
                    </div>
                  </>
                )}
              </section>

              <section className="panel">
                <h2>What this computer offers</h2>
                {activeId ? (
                  <>
                    <p className="hint">A signed announcement that rides the group feed itself — no server, no directory. Other members see it after the next sync; waves3–4 matchmake from these.</p>
                    <div className="lan-cap-flags">
                      {(Object.keys(flagLabels) as Array<keyof CapabilityCaps>).map((key) => (
                        <label key={key} className="lan-cap-flag">
                          <input type="checkbox" checked={capsForm[key]}
                            onChange={(event) => setCapsForm({ ...capsForm, [key]: event.target.checked })} />
                          {flagLabels[key]}
                        </label>
                      ))}
                    </div>
                    <div className="lan-form-row">
                      <input aria-label="Capability detail" value={capsDetail} maxLength={200}
                        onChange={(event) => setCapsDetail(event.target.value)}
                        placeholder="Detail, e.g. RTX 3060, 8 GB" />
                      <button className="home-cta primary" disabled={busy} onClick={saveCapabilities}>Announce</button>
                    </div>
                    {announcements.length > 0 && (
                      <div className="lan-cap-list">
                        {announcements.map((item) => (
                          <div key={item.peerId} className="lan-cap-row">
                            <strong>@{item.username}</strong>
                            <span>
                              {(['gpu', 'compute', 'label'] as Array<keyof CapabilityCaps>)
                                .filter((key) => item.caps[key])
                                .map((key) => (key === 'gpu' ? 'GPU' : key === 'compute' ? 'needs compute' : 'can label'))
                                .join(' · ') || 'no flags'}
                            </span>
                            {item.detail ? <em>{item.detail}</em> : null}
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <p className="hint">Choose a group first — announcements live inside a group's feed.</p>
                )}
              </section>

              <section className="panel">
                <h2>Make a group</h2>
                <p className="hint">Create a group on one computer, then use its invite code on the others.</p>
                <div className="lan-form-row">
                  <input aria-label="New group name" value={name} maxLength={50} onChange={(event) => setName(event.target.value)} placeholder="Group name" />
                  <button className="home-cta primary" disabled={busy || !name.trim()} onClick={create}>Create</button>
                </div>
                {createdCode && createdCodeFor === activeId && <div className="lan-code-wrap">
                  <label htmlFor="lan-invite">Private invite code</label>
                  <textarea id="lan-invite" readOnly value={createdCode} rows={3} onFocus={(event) => event.currentTarget.select()} />
                  <button className="home-cta" onClick={copyCode}>Copy invite code</button>
                  <small>Anyone with this code can join. Share it only with people you trust.</small>
                </div>}
              </section>

              <section className="panel">
                <h2>Join or update a group</h2>
                <p className="hint">Paste the code shared by the computer that created the group. If you already joined and the creator changed access, paste their latest code here to update the key.</p>
                <textarea aria-label="Invite code" value={inviteCode} onChange={(event) => setInviteCode(event.target.value)} rows={3} placeholder="Paste the full invite code" />
                <button className="home-cta" disabled={busy || !inviteCode.trim()} onClick={join}>Join group</button>
              </section>

              <section className="panel">
                <h2>Your groups</h2>
                {groups.length === 0 ? <p className="hint">No groups yet. Create one or join with an invite code.</p> : groups.map((group) => (
                  <button key={group.id} className={`lan-group-choice ${activeId === group.id ? 'active' : ''}`} onClick={() => setActiveId(group.id)}>
                    <strong>{group.name}</strong>
                    <span>{group.messageCount} message{group.messageCount === 1 ? '' : 's'}</span>
                    {unread[group.id] ? <em className="lan-unread-pill">{unread[group.id] > 99 ? '99+' : unread[group.id]} new</em> : null}
                  </button>
                ))}
                <p className="hint lan-alert-hint">Unread counts are kept on this computer only, and clear themselves when you open the group while CNNbuddy is visible.</p>
              </section>
            </div>

            <section className="panel lan-chat">
              <div className="lan-chat-head">
                <h2>{activeGroup?.name || 'Choose a group'}</h2>
                {activeId && <button className="home-cta" onClick={toggleAlerts}>{alertsOn ? 'Turn off desktop alerts' : 'Turn on desktop alerts'}</button>}
              </div>
              {activeId && <small className="lan-alert-note">
                {alertsBlocked
                  ? 'This browser blocked desktop alerts. Unread counts still appear next to each group.'
                  : alertsOn
                    ? 'Desktop alerts are on: they appear when a group receives messages while CNNbuddy is in the background.'
                    : 'Optional: get a system alert when a group receives messages while CNNbuddy is in the background.'}
              </small>}
              {activeId ? <>
                {activeId && unread[activeId] ? <div className="lan-unread-banner">
                  <span>{unread[activeId]} unread message{unread[activeId] === 1 ? '' : 's'} in this group.</span>
                  <button className="home-cta" onClick={markRead}>Mark as read</button>
                </div> : null}
                {activeGroup?.isOwner && <div className="lan-sync-box lan-member-tools">
                  <h3>Group access</h3>
                  <p className="hint">Only computers whose message has synced to this group owner appear below. A computer that joined but has not posted and synced may not be listed.</p>
                  <button className="home-cta" disabled={busy} onClick={rotateInvite}>Replace invite code</button>
                  <small>This changes the shared key, so older invite codes can no longer sync with this computer’s updated group. Give the new code only to computers you want to keep; update them promptly. Until updated, old-key computers may still sync with one another.</small>
                  {activeGroup.members.filter((member) => member !== activeGroup.peerId).map((member) => (
                    <div className="lan-member-row" key={member}>
                      <span>Computer {member.slice(0, 12)}…</span>
                      <button className="home-cta danger" disabled={busy} onClick={() => removeMember(member)}>Remove</button>
                    </div>
                  ))}
                  {activeGroup.members.length <= 1 && <small>No other known message-author computers to remove yet.</small>}
                  {createdCode && createdCodeFor === activeId && <div className="lan-code-wrap">
                    <label htmlFor="lan-current-invite">Current invite code</label>
                    <textarea id="lan-current-invite" readOnly value={createdCode} rows={3} onFocus={(event) => event.currentTarget.select()} />
                    <button className="home-cta" onClick={copyCode}>Copy new invite code</button>
                    <small>Keep this code private. It allows a computer to join or rejoin this group.</small>
                  </div>}
                </div>}
                {activeGroup && activeGroup.ownerSupported && !activeGroup.isOwner && <p className="hint">Only the computer that created this group can replace invites or remove known members.</p>}
                {activeGroup && !activeGroup.ownerSupported && <p className="hint">This older group has no owner key for safe membership changes. Create a new group and invite trusted computers to use these controls.</p>}
                <div className="lan-sync-box">
                  <label htmlFor="lan-retention">Message history on this PC</label>
                  <select id="lan-retention" value={activeGroup?.retentionSeconds ?? 0} disabled={busy}
                          onChange={(event) => setRetention(Number(event.target.value))}>
                    <option value={0}>Keep permanently (encrypted locally)</option>
                    <option value={86400}>Temporary — hide after 24 hours on this PC</option>
                  </select>
                  <small>Temporary mode removes message text and related local file chunks older than 24 hours from this PC’s active CNNbuddy data, using periodic cleanup while the backend is running and cleanup again at startup. Peers keep copies they already received. Signed hash checkpoints stay so newer messages remain verifiable. Rewriting app data cannot promise forensic erasure from SSD snapshots or backups.</small>

                  <h3>Sync with one computer now</h3>
                  <label htmlFor="lan-peer">Other computer’s private LAN IP or Internet HTTPS address</label>
                  <div className="lan-form-row">
                    <input id="lan-peer" value={peerUrl} onChange={(event) => setPeerUrl(event.target.value)} placeholder="http://192.168.1.42:8000 or https://peer.example.com" />
                    <button className="home-cta" disabled={busy || !peerUrl.trim()} onClick={sync}>{busy ? 'Working…' : 'Sync messages'}</button>
                  </div>
                  <small>Find computers on your local network with the button below, or enter a private LAN address / publicly reachable HTTPS peer address. Both computers must be online and reachable; sync messages first so both know the signed file receipts.</small>
                  <button className="home-cta" disabled={busy || !peerUrl.trim()} onClick={syncFiles}>{busy ? 'Working…' : 'Sync shared files'}</button>
                  <button className="home-cta lan-find" disabled={busy} onClick={discover}>{busy ? 'Looking…' : 'Find nearby CNNbuddy computers'}</button>
                  {nearbyPeers.map((peer) => <div className="lan-peer-choice" key={peer.peerId}>
                    <button className="lan-peer-pick" onClick={() => { setPeerUrl(peer.peerUrl); setNotice(`Selected computer ${peer.peerId.slice(0, 8)}. Sync messages to exchange them.`) }}>
                      <strong>CNNbuddy computer {peer.peerId.slice(0, 8)}</strong><span>{peer.address}</span>
                    </button>
                    <button className="home-cta" disabled={busy || savedPeers.length >= maxPeers} onClick={() => addSavedPeer(peer.peerUrl)}>Save as trusted</button>
                  </div>)}

                  <button className="home-cta" disabled={busy || !peerUrl.trim() || savedPeers.length >= maxPeers} onClick={() => addSavedPeer(peerUrl)}>Add this address to the trusted list</button>

                  <div className="lan-auto-sync">
                    <h3>Automatic background sync</h3>
                    <label htmlFor="lan-auto-peers">Trusted addresses on this computer (up to {maxPeers})</label>
                    {savedPeers.length === 0
                      ? <small className="lan-empty">No trusted address saved yet. Add one below, press “Add this address to the trusted list” after typing it above, or use “Save as trusted” on a computer you found.</small>
                      : <div className="lan-peer-list">
                          {savedPeers.map((url) => {
                            const status = peerStatuses.find((peer) => peer.url === url)
                            return <div className="lan-saved-peer" key={url}>
                              <span className="lan-saved-url">{url}</span>
                              <span className="lan-saved-actions">
                                <button className="home-cta" disabled={busy} onClick={() => { setPeerUrl(url); setNotice(`Manual sync will now use ${url}.`) }}>Use for manual sync</button>
                                <button className="home-cta danger" disabled={busy} onClick={() => removeSavedPeer(url)}>Remove</button>
                              </span>
                              {status?.lastError
                                ? <small className="lan-peer-error">Last issue: {status.lastError}</small>
                                : <small className="lan-peer-ok">Last success: {formatWhen(status?.lastSuccess)}{status?.lastSuccess ? ` · ${status.newMessages || 0} new message(s), ${status.filesSent || 0} file(s) sent, ${status.filesReceived || 0} received` : ''}</small>}
                            </div>
                          })}
                        </div>}
                    <div className="lan-form-row">
                      <input id="lan-auto-peers" value={newPeer} onChange={(event) => setNewPeer(event.target.value)} placeholder="http://192.168.1.42:8000 or https://peer.example.com" />
                      <button className="home-cta" disabled={busy || !newPeer.trim() || savedPeers.length >= maxPeers} onClick={() => addSavedPeer(newPeer)}>Add peer</button>
                    </div>
                    <label className="lan-check"><input type="checkbox" checked={autoSyncEnabled} disabled={busy} onChange={(event) => setAutoSyncEnabled(event.target.checked)} /> Turn on automatic background sync to these trusted peers</label>
                    <label htmlFor="lan-auto-interval">Check about every</label>
                    <select id="lan-auto-interval" value={autoSyncInterval} disabled={busy} onChange={(event) => setAutoSyncInterval(Number(event.target.value))}>
                      <option value={60}>1 minute</option><option value={300}>5 minutes</option><option value={900}>15 minutes</option><option value={3600}>1 hour</option><option value={86400}>24 hours</option>
                    </select>
                    <button className="home-cta primary" disabled={busy || (autoSyncEnabled && savedPeers.length === 0)} onClick={saveAutoSync}>Save automatic sync</button>
                    {settingsChanged && <small className="lan-unsaved">Not saved yet — press “Save automatic sync” to store these changes on this computer.</small>}
                    <small>Only the addresses in this list are contacted. This setting never discovers peers, never accepts new ones, and does not open an incoming Internet port; a public HTTPS address you explicitly save can still be contacted if it is reachable. Sync runs while CNNbuddy is running, messages first and then files, and a missed check retries later. Each address reports its own result above, so one offline computer does not hide the others. Group-level last success: {formatWhen(activeGroup?.autoSync?.lastSuccess)}. {activeGroup?.autoSync?.lastError ? `Last issue: ${activeGroup.autoSync.lastError}` : ''} Turning automatic sync off keeps your saved addresses. In the desktop app, enable “Keep running in tray after closing the window” in the tray menu to keep it working with the window closed; choose Quit to stop background activity.</small>
                  </div>
                </div>
                <section className="lan-sync-box">
                  <h3>Files shared in this group</h3>
                  <p className="hint">Files are split into 1 MiB chunks, encrypted on this PC and while sent, and checked against the signed SHA-256 receipt. Each file is limited to 128 MiB and each group to 100 files / 512 MiB total. At a sustained 20 Mbps, 128 MiB takes about 55 seconds in ideal conditions; actual transfers can take longer, and this LAN-only version does not combine bandwidth across multiple computers. Share only files you have permission to distribute; LAN peers who know the invite can receive them. CNNbuddy does not scan files for viruses, so files that can run programs are labelled — decide before opening one.</p>
                  <label className="home-cta lan-file-picker" style={{ display: 'inline-block', cursor: 'pointer' }}>
                    Choose a file to share
                    <input type="file" hidden disabled={busy} onChange={(event) => { shareFile(event.target.files?.[0]); event.currentTarget.value = '' }} />
                  </label>
                  {sharedFiles.length === 0 ? <p className="hint">No file receipts in this group yet.</p> : sharedFiles.map((file) => {
                    const risk = fileRisk(file.name)
                    return <div className="lan-member-row" key={file.fileId}>
                      <span>📎 {file.name} · {formatBytes(file.size)} · {file.complete ? 'verified on this PC' : 'not downloaded here'}
                        {risk.label ? <em className={`lan-risk ${risk.level}`}>{risk.label}</em> : null}
                      </span>
                      {file.complete && <a className="home-cta" href={`/api/lan-files/${activeId}/${file.fileId}`} download={file.name}>Download</a>}
                    </div>
                  })}
                </section>
                <section className="lan-sync-box">
                  <h3>Group dataset (collective data)</h3>
                  <p className="hint">A file joins the dataset only with a signed consent naming its license (MIT, Apache-2.0, CC…) and its purpose. The pin below re-hashes every byte against the signed receipts each time this panel loads; it changes only when the group adds files. Disputes are signed and append-only — moderators dismiss or uphold them, nothing is ever deleted.</p>
                  <div className="lan-member-row">
                    <label className="home-cta lan-file-picker" style={{ display: 'inline-block', cursor: 'pointer' }}>
                      Choose a file to contribute
                      <input type="file" hidden disabled={busy} onChange={(event) => { shareContribution(event.target.files?.[0]); event.currentTarget.value = '' }} />
                    </label>
                    <select aria-label="License" value={contributeLicense} onChange={(event) => setContributeLicense(event.target.value)}>
                      {['MIT', 'Apache-2.0', 'cc0-1.0', 'cc-by-4.0', 'cc-by-sa-4.0', 'group-internal'].map((value) => <option key={value} value={value}>{value}</option>)}
                    </select>
                    <select aria-label="Purpose" value={contributePurpose} onChange={(event) => setContributePurpose(event.target.value)}>
                      <option value="training">training</option>
                      <option value="any-purpose">any-purpose</option>
                    </select>
                  </div>
                  {dataset ? (
                    <>
                      <div className="lan-member-row">
                        <span>{dataset.pin?.ok ? '✅' : '⛔'} dataset pin {dataset.pin?.ok ? 'verified' : 'refused'} · {dataset.files ?? 0} file(s) · consent {dataset.consent?.consented ?? 0} · labels {dataset.labels?.tasks ?? 0} task(s)</span>
                        <button className="home-cta" disabled={busy} onClick={verifyDataset}>Verify now</button>
                        <button className="home-cta" disabled={busy} onClick={writeDatasetCopies}>Write local copies</button>
                      </div>
                      {!dataset.pin?.ok && <p className="hint">{dataset.pin?.reason || 'No verified manifest on this computer yet.'}</p>}
                      {(dataset.consent?.missing?.length ?? 0) > 0 && <p className="lan-risk warn">No consent for: {dataset.consent?.missing?.join(', ')}</p>}
                      {(dataset.chunks?.incomplete?.length ?? 0) > 0 && <p className="lan-risk warn">Chunks missing here: {dataset.chunks?.incomplete?.join(', ')} — run “Sync shared files”.</p>}
                      {(dataset.warnings || []).map((warning) => <p className="hint" key={warning}>⚠ {warning}</p>)}
                      <div className="lan-member-row">
                        <input aria-label="Dispute target file" list="lan-dataset-files" value={flagTarget} onChange={(event) => setFlagTarget(event.target.value)} placeholder="fileId to dispute" style={{ minWidth: '18rem' }} />
                        <datalist id="lan-dataset-files">{sharedFiles.map((file) => <option key={file.fileId} value={file.fileId}>{file.name}</option>)}</datalist>
                        <input aria-label="Dispute reason" value={flagReason} onChange={(event) => setFlagReason(event.target.value)} placeholder="Why is it wrong?" maxLength={120} />
                        <button className="home-cta" disabled={busy || !flagTarget.trim() || !flagReason.trim()} onClick={raiseDispute}>Raise dispute</button>
                        <button className="home-cta" disabled={busy || !flagTarget.trim()} onClick={() => resolveDispute('dismiss')}>Moderator: dismiss</button>
                        <button className="home-cta" disabled={busy || !flagTarget.trim()} onClick={() => resolveDispute('uphold')}>Moderator: uphold</button>
                      </div>
                      {datasetFlags.map((flag) => (
                        <div className="lan-member-row" key={flag.fileId}>
                          <span>🚩 {flag.open} open dispute(s) on {flag.fileId.slice(0, 12)}… — {flag.flags.map((item) => item.reason).join(' · ')}</span>
                        </div>
                      ))}
                      {scores.length > 0 && (
                        <table className="lan-scores">
                          <thead><tr><th>Member</th><th>Files</th><th>Consents</th><th>Labels</th><th>Votes</th><th>Score</th></tr></thead>
                          <tbody>{scores.map((row) => (
                            <tr key={row.peerId}>
                              <td>{row.username || row.peerId.slice(0, 8)}{row.banned ? ' (banned)' : ''}</td>
                              <td>{row.files}</td><td>{row.consents}</td><td>{row.tasks}</td><td>{row.votes}</td><td>{row.score}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      )}
                      {(dataset.health || []).map((entry, index) => (
                        <p className="hint" key={`${entry.kind}-${index}`}>{entry.kind} {entry.name || ''}: {entry.summary || (entry.ok ? 'ok' : 'needs attention')}</p>
                      ))}
                    </>
                  ) : <p className="hint">The dataset panel loads with this group — pin, scores, and disputes appear here.</p>}
                </section>
                <section className="lan-sync-box">
                  <h3>Group compute (independent jobs)</h3>
                  <p className="hint">Jobs run over files this group has shared: task <em>i</em> hashes its byte-range of the file, so any member holding a verified copy can run the work and anyone else can recompute the result from the same bytes. Claims are signed, the first claim on a task pays once, and banned members count nowhere. The effort table is a record of who helped — it is not payment, and nothing here converts it into money. This computer only runs tasks you switch on, while it is idle (20%+ free), and pauses when the machine is busy.</p>
                  <div className="lan-member-row">
                    <select aria-label="Job file" value={jobFileId} onChange={(event) => setJobFileId(event.target.value)}>
                      <option value="">Choose a shared file…</option>
                      {sharedFiles.map((file) => <option key={file.fileId} value={file.fileId}>{file.name} ({formatBytes(file.size)})</option>)}
                    </select>
                    <input aria-label="Task count" type="number" min={1} max={1000} value={jobTaskCount}
                      onChange={(event) => setJobTaskCount(event.target.value)} style={{ width: '6rem' }} />
                    <button className="home-cta" disabled={busy || !jobFileId} onClick={submitComputeJob}>Submit job</button>
                  </div>
                  {computeJobs.length === 0 ? <p className="hint">No compute jobs in this group yet.</p> : computeJobs.map((job) => (
                    <div className="lan-member-row" key={job.jobId}>
                      <span>
                        {job.claimed >= job.taskCount ? '✅' : '⚙'} {job.taskCount} task(s) · {job.claimed} claimed{job.unclaimed > 0 ? ` · ${job.unclaimed} open` : ''} · file {job.fileId.slice(0, 10)}…
                        {taskDetail[job.jobId] && (
                          <span className="lan-task-strip">
                            {' · '}
                            {taskDetail[job.jobId].tasks.map((task, index) => task
                              ? <em key={index} title={`${task.username}: ${task.outputHash}`}>✓{index}</em>
                              : <em key={index}>○{index}</em>)}
                            {taskDetail[job.jobId].duplicateClaims > 0 && <span> ({taskDetail[job.jobId].duplicateClaims} duplicate claim(s) recorded, not paid)</span>}
                          </span>
                        )}
                      </span>
                      <button className="home-cta" disabled={busy} onClick={() => toggleJobDetail(job.jobId)}>
                        {taskDetail[job.jobId] ? 'Hide tasks' : 'Tasks'}
                      </button>
                    </div>
                  ))}
                  <div className="lan-member-row">
                    <label className="hint" style={{ cursor: 'pointer' }}>
                      <input type="checkbox" checked={workerConsent} onChange={(event) => setWorkerConsent(event.target.checked)} />
                      {' '}I agree to run tasks on this computer while it is idle — consent is checked on every run, and work pauses when this machine is busy
                    </label>
                    <button className="home-cta" disabled={busy || !workerConsent} onClick={runTasks}>Run tasks now</button>
                  </div>
                  {computeEffort.length > 0 && (
                    <table className="lan-scores">
                      <thead><tr><th>Member</th><th>Jobs</th><th>Tasks won</th><th>Claims</th></tr></thead>
                      <tbody>{computeEffort.map((row) => (
                        <tr key={row.peerId}>
                          <td>{row.username || row.peerId.slice(0, 8)}{row.banned ? ' (banned)' : ''}</td>
                          <td>{row.jobs}</td><td>{row.tasksWon}</td><td>{row.claims}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  )}
                </section>
                <section className="lan-sync-box">
                  <h3>Training runs (tamper-proof history)</h3>
                  <p className="hint">Every run is a signed, append-only checkpoint chain: each round links to the one before it by hash, so skipped, reordered or edited history fails verification by arithmetic. Before round N+1 can build on round N, a member other than the submitter must spot-check the weights against held-out data and post a signed verdict; a signed refusal excludes that checkpoint entirely — the round stays open for an honest re-submission. When a round simply never happens, a signed close names the stragglers and lets the chain skip it. This is a record of what happened, not payment.</p>
                  <div className="lan-member-row">
                    <input aria-label="Run title" value={runTitle} maxLength={120}
                      onChange={(event) => setRunTitle(event.target.value)} placeholder="Run title…" />
                    <input aria-label="Run dataset note" value={runDataset} maxLength={80}
                      onChange={(event) => setRunDataset(event.target.value)} placeholder="dataset note (optional)" />
                    <button className="home-cta" disabled={busy || !runTitle.trim()} onClick={startTrainingRun}>Start run</button>
                  </div>
                  {trainingRuns.length === 0 ? <p className="hint">No training runs in this group yet.</p> : trainingRuns.map((runRow) => (
                    <div className="lan-member-row" key={runRow.runId}>
                      <span>
                        {runRow.ok ? '✅' : '⛔'} {runRow.title} · {runRow.headRound === null ? 'no checkpoints yet' : `round ${runRow.headRound}`}
                        {runRow.refused > 0 ? ` · ${runRow.refused} refused` : ''}
                        {!runRow.ok && runRow.reasons.length > 0 ? ` · ${runRow.reasons[0]}` : ''}
                      </span>
                      <button className="home-cta" disabled={busy} onClick={() => toggleRunDetail(runRow.runId)}>
                        {runDetail[runRow.runId] ? 'Hide' : 'Open'}
                      </button>
                    </div>
                  ))}
                  {activeRunId && runDetail[activeRunId] && (
                    <div className="lan-run-detail">
                      <p className="hint">
                        {runDetail[activeRunId].head
                          ? `Head: round ${runDetail[activeRunId].headRound} · ${runDetail[activeRunId].head.slice(0, 12)}…`
                          : 'No canonical checkpoint yet.'}
                        {runDetail[activeRunId].closedRounds.length > 0 && ` · closed rounds: ${runDetail[activeRunId].closedRounds.join(', ')}`}
                        {!runDetail[activeRunId].ok && ` · verification FAILED: ${runDetail[activeRunId].reasons.join('; ')}`}
                      </p>
                      {runDetail[activeRunId].canonical.map((row) => (
                        <div className="lan-member-row" key={row.checkpointId}>
                          <span>✔ round {row.round} · {row.username || row.author.slice(0, 8)}… · {JSON.stringify(row.metrics)} · {row.checkpointId.slice(0, 12)}…</span>
                        </div>
                      ))}
                      {runDetail[activeRunId].verdicts.map((row, index) => (
                        <div className="lan-member-row" key={`${row.checkpointId}-${index}`}>
                          <span>{row.verdict === 'accept' ? '👍' : '👎'} {row.verdict} · {row.check} · {row.username || 'unknown'} — {row.detail} <small>({row.checkpointId.slice(0, 10)}…)</small></span>
                        </div>
                      ))}
                      {runDetail[activeRunId].closes.map((row) => (
                        <div className="lan-member-row" key={`close-${row.round}`}>
                          <span>🔒 round {row.round} closed by {row.username || 'unknown'} · stragglers: {row.stragglers.length > 0 ? row.stragglers.map((id) => id.slice(0, 8) + '…').join(', ') : 'none named'}</span>
                        </div>
                      ))}
                      {runDetail[activeRunId].refused.map((row) => (
                        <p className="hint" key={`ref-${row.checkpointId}`}>⛔ round {row.round} refused: {row.reason}</p>
                      ))}
                      {runDetail[activeRunId].orphans.map((row) => (
                        <p className="hint" key={`or-${row.checkpointId}`}>↩ round {row.round} orphaned: {row.reason}</p>
                      ))}
                      {runDetail[activeRunId].broken.map((row) => (
                        <p className="hint" key={`br-${row.checkpointId}`}>⚠ round {row.round} broken: {row.reason}</p>
                      ))}
                      <div className="lan-member-row">
                        <input aria-label="Checkpoint round" type="number" min={0} max={9999} value={ckptForm.round}
                          onChange={(event) => setCkptForm({ ...ckptForm, round: event.target.value })} style={{ width: '5.5rem' }} />
                        <input aria-label="Weights hash" value={ckptForm.weightsHash}
                          onChange={(event) => setCkptForm({ ...ckptForm, weightsHash: event.target.value })}
                          placeholder="sha256 of the weights (64 hex)" style={{ minWidth: '17rem' }} />
                        <input aria-label="Declared loss" type="number" step="any" value={ckptForm.loss}
                          onChange={(event) => setCkptForm({ ...ckptForm, loss: event.target.value })}
                          placeholder="loss" style={{ width: '5.5rem' }} />
                        <input aria-label="Declared accuracy" type="number" step="any" value={ckptForm.accuracy}
                          onChange={(event) => setCkptForm({ ...ckptForm, accuracy: event.target.value })}
                          placeholder="accuracy" style={{ width: '5.5rem' }} />
                        <button className="home-cta" disabled={busy || ckptForm.weightsHash.trim().length !== 64}
                          onClick={postCheckpointNow}>Post checkpoint</button>
                      </div>
                      <div className="lan-member-row">
                        <select aria-label="Checkpoint to spot-check" value={spotForm.checkpointId}
                          onChange={(event) => setSpotForm({ ...spotForm, checkpointId: event.target.value })}>
                          <option value="">Spot-check checkpoint…</option>
                          {runDetail[activeRunId].canonical.map((row) => (
                            <option key={row.checkpointId} value={row.checkpointId}>round {row.round} · {row.checkpointId.slice(0, 10)}…</option>
                          ))}
                        </select>
                        <input aria-label="Measured loss" type="number" step="any" value={spotForm.loss}
                          onChange={(event) => setSpotForm({ ...spotForm, loss: event.target.value })}
                          placeholder="measured loss" style={{ width: '6.5rem' }} />
                        <input aria-label="Measured accuracy" type="number" step="any" value={spotForm.accuracy}
                          onChange={(event) => setSpotForm({ ...spotForm, accuracy: event.target.value })}
                          placeholder="measured accuracy" style={{ width: '7.5rem' }} />
                        <button className="home-cta" disabled={busy || !spotForm.checkpointId}
                          onClick={runSpotCheck}>Post my verdict</button>
                        <button className="home-cta" disabled={busy} onClick={closeNextRound}>
                          Close round {(runDetail[activeRunId].headRound ?? -1) + 1} (names stragglers)
                        </button>
                      </div>
                    </div>
                  )}
                </section>
                <section className="lan-sync-box">
                    <h3>Adapters (LoRA gossip)</h3>
                    <p className="hint">
                      Large groups fine-tune by gossiping small signed adapter artifacts over
                      the feed the group already syncs, merging low-frequency — constant
                      per-step model sync is the WAN wall, so this pattern carries ~875x less
                      per cycle than the full model (capacity math + honest limits:
                      GROUPS_AT_SCALE §7; the table is labelled simulation, the real rung is
                      checklist 42). Every artifact links to its parent by hash (genesis or an
                      artifact you can see), the pending merge plan is each member's latest
                      un-merged artifact computed identically on every store, and a merge pins
                      sorted input ids plus the merged output hash — re-run the merge, get the
                      same bytes. This is a record, not payment.
                    </p>
                    <div className="lan-member-row">
                      <select aria-label="Adapter parent" value={artForm.parent}
                              onChange={(event) => setArtForm({ ...artForm, parent: event.target.value })}>
                        <option value={LORA_GENESIS}>genesis — adapter from the base model</option>
                        {adapterArtifacts.map((artifact) => (
                          <option key={artifact.artifactId} value={artifact.artifactId}>
                            {artifact.username || artifact.author.slice(0, 8)} · rank {artifact.rank} · {artifact.artifactId.slice(0, 8)}…
                          </option>
                        ))}
                      </select>
                      <input aria-label="Rank" type="number" min={1} max={128} style={{ width: '4.5rem' }}
                             value={artForm.rank}
                             onChange={(event) => setArtForm({ ...artForm, rank: event.target.value })} />
                      <input aria-label="Alpha" type="number" step="any" min={0} style={{ width: '4.5rem' }}
                             value={artForm.alpha}
                             onChange={(event) => setArtForm({ ...artForm, alpha: event.target.value })} />
                      <input aria-label="Steps" type="number" min={1} style={{ width: '5rem' }}
                             value={artForm.steps}
                             onChange={(event) => setArtForm({ ...artForm, steps: event.target.value })} />
                      <input aria-label="Adapter weights hash" placeholder="adapter sha256 (64 hex)"
                             style={{ minWidth: '16rem', flex: '1 1 16rem' }} value={artForm.weightsHash}
                             onChange={(event) => setArtForm({ ...artForm, weightsHash: event.target.value })} />
                      <input aria-label="Loss" type="number" step="any" placeholder="loss" style={{ width: '5rem' }}
                             value={artForm.loss}
                             onChange={(event) => setArtForm({ ...artForm, loss: event.target.value })} />
                      <input aria-label="Accuracy" type="number" step="any" placeholder="accuracy" style={{ width: '5.5rem' }}
                             value={artForm.accuracy}
                             onChange={(event) => setArtForm({ ...artForm, accuracy: event.target.value })} />
                      <button disabled={busy || artForm.weightsHash.trim().length !== 64} onClick={postAdapter}>
                        Post artifact
                      </button>
                    </div>
                    {adapterArtifacts.map((artifact) => (
                      <div className="lan-member-row" key={artifact.artifactId}>
                        <span>🧩 {artifact.username || artifact.author.slice(0, 8)} · rank {artifact.rank} · α {artifact.alpha} · {artifact.steps} steps</span>
                        <span className="hint">parent {artifact.parent.slice(0, 8)}… · {artifact.artifactId.slice(0, 10)}… · loss {artifact.metrics.loss ?? '—'} · acc {artifact.metrics.accuracy ?? '—'}</span>
                      </div>
                    ))}
                    {mergePlan.length > 0 ? (
                      <>
                        <p className="hint">
                          Pending merge plan — latest un-merged artifact per member (banned
                          members excluded), identical on every store, in artifactId order:
                        </p>
                        {mergePlan.map((row) => (
                          <div className="lan-member-row" key={row.artifactId}>
                            <span>🧩 {row.username || row.author.slice(0, 8)} · rank {row.rank} · {row.artifactId.slice(0, 10)}…</span>
                            <span className="hint">parent {row.parent.slice(0, 8)}… · {row.weightsHash.slice(0, 12)}…</span>
                          </div>
                        ))}
                        <div className="lan-member-row">
                          <input aria-label="Merge round" type="number" min={0} style={{ width: '5.5rem' }}
                                 value={mergeForm.round}
                                 onChange={(event) => setMergeForm({ ...mergeForm, round: event.target.value })} />
                          <input aria-label="Merged adapter hash" placeholder="merged adapter sha256 (64 hex)"
                                 style={{ minWidth: '16rem', flex: '1 1 16rem' }} value={mergeForm.outputWeightsHash}
                                 onChange={(event) => setMergeForm({ ...mergeForm, outputWeightsHash: event.target.value })} />
                          <button disabled={busy || mergeForm.outputWeightsHash.trim().length !== 64}
                                  onClick={pinMerge}>Pin merge</button>
                        </div>
                      </>
                    ) : (
                      <p className="hint">No pending plan — every member's latest adapter is already merged (or none have posted one yet).</p>
                    )}
                    {mergeRecords.map((merge) => (
                      <div className="lan-member-row" key={merge.mergeId}>
                        <span>🔁 merge round {merge.round} · {merge.inputs.length} input(s) · out {merge.outputWeightsHash.slice(0, 12)}… · {merge.username || 'member'}</span>
                        <span className="hint">{merge.inputs.map((input) => input.slice(0, 8)).join(' + ')} → {merge.outputWeightsHash.slice(0, 10)}…</span>
                      </div>
                    ))}
                </section>
                <div className="lan-search">
                  <input aria-label="Search messages in this group" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search these messages…" />
                  {query ? <button className="home-cta" onClick={() => setSearch('')}>Clear</button> : null}
                  <small>{query
                    ? `${visibleMessages.length} of ${messages.length} message${messages.length === 1 ? '' : 's'} stored on this computer match “${search.trim()}”.`
                    : `Searches the ${messages.length} message${messages.length === 1 ? '' : 's'} stored on this computer. Messages already redacted by 24-hour mode have no text left to find.`}</small>
                </div>
                {blocked.length > 0 && (
                  <div className="lan-blocked-bar">
                    <strong>{blocked.length} author{blocked.length === 1 ? '' : 's'} blocked on this computer</strong>
                    <span className="hint">Hidden here only — other members still see their messages, and they are not told.</span>
                    {blocked.map((peerId) => (
                      <button key={peerId} className="home-cta" onClick={() => unblockAuthor(peerId)}>Unblock {peerId.slice(0, 8)}…</button>
                    ))}
                  </div>
                )}
                <div className="lan-messages" aria-live="polite">
                  {messages.length === 0 ? <p className="hint">No messages yet. Send one, then sync with another computer.</p>
                    : visibleMessages.length === 0 ? <p className="hint">No stored message matches that search.</p>
                    : visibleMessages.map((message) => (
                    <div key={`${message.author}-${message.seq}`} className={`lan-message ${message.mine ? 'mine' : ''}`}>
                      <small>{senderLabel(message)} · {new Date(message.timestamp * 1000).toLocaleString()}</small>
                      <p>{message.text}</p>
                      {!message.mine && (
                        <small className="lan-message-actions">
                          <button className="home-cta" onClick={() => blockAuthor(message)}>Block</button>
                          <button className="home-cta" onClick={() => reportAuthor(message)}>Report</button>
                        </small>
                      )}
                    </div>
                  ))}
                </div>
                <form className="lan-compose" onSubmit={(event) => { event.preventDefault(); if (text.trim()) void send() }}>
                  <textarea aria-label="Message" value={text} maxLength={2000} onChange={(event) => setText(event.target.value)} rows={2} placeholder="Write a short message…" />
                  <button className="home-cta primary" type="submit" disabled={busy || !text.trim()}>Send</button>
                </form>
              </> : <p className="hint">Create a group or join one to see its messages.</p>}
            </section>
          </div>
        )}
        {notice && <div className="lan-notice" role="status">{notice}</div>}
        {enabled === null && <p className="hint">Checking whether home groups are turned on…</p>}
      </div>
    </div>
  )
}

function intervalLabel(seconds: number) {
  if (seconds < 60) return `${seconds} seconds`
  if (seconds < 3600) return `${Math.round(seconds / 60)} minute${seconds === 60 ? '' : 's'}`
  if (seconds < 86400) return `${Math.round(seconds / 3600)} hour${seconds === 3600 ? '' : 's'}`
  return '24 hours'
}
