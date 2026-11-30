import { useCallback, useEffect, useState } from 'react'

interface Group {
  id: string
  name: string
  messageCount: number
  lastMessage: string
  peerId: string
  isOwner: boolean
  ownerSupported: boolean
  generation: number
  members: string[]
  revokedPeers: string[]
}
interface Message {
  author: string
  mine: boolean
  text: string
  timestamp: number
  seq: number
}
interface NearbyPeer {
  peerId: string
  address: string
  peerUrl: string
}

export default function LanGroups() {
  const [enabled, setEnabled] = useState<boolean | null>(null)
  const [statusUnavailable, setStatusUnavailable] = useState(false)
  const [groups, setGroups] = useState<Group[]>([])
  const [activeId, setActiveId] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [name, setName] = useState('My home group')
  const [inviteCode, setInviteCode] = useState('')
  const [createdCode, setCreatedCode] = useState('')
  const [createdCodeFor, setCreatedCodeFor] = useState('')
  const [peerUrl, setPeerUrl] = useState('')
  const [nearbyPeers, setNearbyPeers] = useState<NearbyPeer[]>([])
  const [text, setText] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)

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
  }, [])

  const refreshMessages = useCallback(async (id: string) => {
    if (!id) { setMessages([]); return }
    const data = await request(`/api/lan-groups/${id}/messages`)
    setMessages(data.messages || [])
  }, [])

  useEffect(() => {
    request('/api/lan-groups/status')
      .then(async (data) => {
        setEnabled(Boolean(data.enabled))
        if (data.enabled) await refreshGroups()
      })
      .catch((error) => { setEnabled(false); setStatusUnavailable(true); setNotice(error.message) })
  }, [refreshGroups])

  useEffect(() => {
    if (enabled && activeId) refreshMessages(activeId).catch((error) => setNotice(error.message))
  }, [enabled, activeId, refreshMessages])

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

  const send = () => run(async () => {
    if (!activeId) return
    await request(`/api/lan-groups/${activeId}/messages`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }),
    })
    setText('')
    await refreshMessages(activeId)
    await refreshGroups()
  })

  const discover = () => run(async () => {
    setNearbyPeers([])
    const data = await request('/api/lan-groups/discover', { method: 'POST' })
    const peers: NearbyPeer[] = data.peers || []
    setNearbyPeers(peers)
    setNotice(peers.length ? `Found ${peers.length} CNNbuddy computer${peers.length === 1 ? '' : 's'} on this network.` : 'No other computers answered. Check that LAN groups are on and CNNbuddy is running on the same network.')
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

  const activeGroup = groups.find((group) => group.id === activeId)

  const copyCode = async () => {
    try {
      await navigator.clipboard.writeText(createdCode)
      setNotice('Invite code copied. Send it privately to people you trust.')
    } catch { setNotice('Select and copy the invite code below. Keep it private; it lets someone join this group.') }
  }

  return (
    <div className="view-scroll">
      <div className="view-inner lan-groups">
        <div className="view-hero">
          <h1>Home computer groups <span className="pro-badge">LAN</span></h1>
          <p>Share short messages between CNNbuddy computers on the same trusted home or office network. No account or online service needed.</p>
        </div>

        <div className="lan-safety panel">
          <strong>Before you start</strong>
          <p>This feature encrypts message contents while they travel between joined computers and rejects changed or forged messages. Your IP address and roughly how much data is sent remain visible. Messages, group keys, and the owner’s signing key are <b>not encrypted while saved</b> in <code>backend/data/lan_groups.json</code>. Keep invite codes private, use only trusted computers, and avoid public Wi-Fi. A group owner can remove a known message-author computer or replace the invite, but all computers you keep must then enter the new code. This cannot erase messages or secrets already copied by another computer.</p>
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
                    <strong>{group.name}</strong><span>{group.messageCount} message{group.messageCount === 1 ? '' : 's'}</span>
                  </button>
                ))}
              </section>
            </div>

            <section className="panel lan-chat">
              <h2>{activeGroup?.name || 'Choose a group'}</h2>
              {activeId ? <>
                {activeGroup?.isOwner && <div className="lan-sync-box lan-member-tools">
                  <h3>Group access</h3>
                  <p className="hint">Only computers whose message has synced to this group owner appear below. A computer that joined but has not posted and synced may not be listed.</p>
                  <button className="home-cta" disabled={busy} onClick={rotateInvite}>Replace invite code</button>
                  <small>This changes the shared key, so older invite codes can no longer sync with this computer’s updated group. Give the new code only to computers you want to keep; update them promptly. Until updated, old-key computers may still sync with one another.</small>
                  {activeGroup.members.filter((member) => member !== activeGroup.peerId).map((member) => (
                    <div className="lan-member-row" key={member}>
                      <span>Computer {member.slice(0, 12)}…</span>
                      <button className="home-cta" disabled={busy} onClick={() => removeMember(member)}>Remove</button>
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
                  <label htmlFor="lan-peer">Other computer’s address</label>
                  <div className="lan-form-row">
                    <input id="lan-peer" value={peerUrl} onChange={(event) => setPeerUrl(event.target.value)} placeholder="http://192.168.1.42:8000" />
                    <button className="home-cta" disabled={busy || !peerUrl.trim()} onClick={sync}>{busy ? 'Working…' : 'Sync'}</button>
                  </div>
                  <small>Find computers on your local network with the button below, or type a private IP address. Sync again whenever you want new messages.</small>
                  <button className="home-cta lan-find" disabled={busy} onClick={discover}>{busy ? 'Looking…' : 'Find nearby CNNbuddy computers'}</button>
                  {nearbyPeers.map((peer) => <button key={peer.peerId} className="lan-peer-choice" onClick={() => { setPeerUrl(peer.peerUrl); setNotice(`Selected computer ${peer.peerId.slice(0, 8)}. Sync to exchange messages.`) }}>
                    <strong>CNNbuddy computer {peer.peerId.slice(0, 8)}</strong><span>{peer.address}</span>
                  </button>)}
                </div>
                <div className="lan-messages" aria-live="polite">
                  {messages.length === 0 ? <p className="hint">No messages yet. Send one, then sync with another computer.</p> : messages.map((message) => (
                    <div key={`${message.author}-${message.seq}`} className={`lan-message ${message.mine ? 'mine' : ''}`}>
                      <small>{message.mine ? 'You' : `Computer ${message.author.slice(0, 8)}`} · {new Date(message.timestamp * 1000).toLocaleString()}</small>
                      <p>{message.text}</p>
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
