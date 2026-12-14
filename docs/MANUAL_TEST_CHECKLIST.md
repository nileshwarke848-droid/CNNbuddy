# The one manual test list

Everything on this branch that automation cannot prove. The sandbox has **no PyTorch or Pillow runtime, no interactive desktop/browser window, no live Ollama server, no trusted real GGUF sample, and no second computer**, so a large amount of work here is verified only by tests, parity checks, and code review. That is not the same as watching it run.

So: nothing is asked of you while the work is being built. When you are ready, this is the whole
list, in the order that finds problems fastest. Each line says what to do, what you should see, and
what it means if you don't.

Tick them off in the file if you like — it is yours.

---

## A. First, prove the engine runs at all (10 minutes)

1. `./install.sh` (macOS/Linux) or `install.bat` (Windows) on a clean machine.
   - **Expect:** it finishes and says how to start. **If not:** the message should name the missing
     thing (Python version, port 8000 in use, a folder it cannot create).
2. Start it, open the app, pick **MNIST**, press **▶ Train Model** with the starter network, 2 epochs.
   - **Expect:** loss falls, accuracy climbs, a plain-English verdict at the end.
   - **If not:** this is the gate everything else sits behind — nothing below matters until it does.
3. Press **🧪 Check model first** with the starter network, then again after adding a Flatten and a
   2,048-unit Dense block on a 64×64 dataset.
   - **Expect:** both checks report a parameter count plus a plain-English memory cost
     ("about X of weights, Y while training of the Z this PC has"), and the second one warns
     that it will be slow. Compare Z with Task Manager (Windows) or Activity Monitor
     (macOS) — that number is read from the operating system and has never been checked on
     real Windows.
   - **If not:** if Z is missing, the memory reader could not read this machine and the app
     should have said so in the warning instead of guessing; if the number is wrong, the
     reader in `backend/app/model_limits.py` (`total_ram_bytes`) is wrong on this platform.
4. Open **🔥 Grad-CAM**, upload any picture, press *Show me*.
   - **Expect:** a warm overlay and a raw heatmap, plus the label and confidence.

## B. The fourteen new blocks (20 minutes)

Each of these trains, exports and predicts, but none has ever been run.

5. Add **Bottleneck** and **Inverted Residual** to a small CIFAR-10 network and train 2 epochs.
   - **Expect:** shapes on the canvas match the exported file; the run finishes; the Bottleneck's
     output really is four times the filters you set.
6. Add **Spatial Attention** after a Conv + ReLU, train, then run Grad-CAM.
   - **Expect:** training works and Grad-CAM still explains a *feature* map, not the 0–1 mask.
7. Add **Pad**, **Resize**, **Upsample Conv**, **Pixel Shuffle**, **Pool-to-size**,
   **Global Max Pool** — one at a time — and check the canvas shape against the exported code.
   - **Expect:** they agree exactly. **Pixel Shuffle** should refuse (with the reason) unless the
     channel count divides by the scale squared.
8. Add **GroupNorm** and train with a batch size of 2.
   - **Expect:** it trains steadily where BatchNorm would be noisy. After a **Flatten** it should
     say it became LayerNorm — in the settings panel and in the exported code.
9. Add **Noise** and **Alpha Dropout**, train, then predict.
   - **Expect:** the exported file shows the noise is training-only; predictions on the same picture
     twice give the *same* answer.
10. **Inspect** a trained model that uses Bottleneck / Inverted Residual / Spatial Attention /
   Upsample Conv / GroupNorm.
   - **Expect:** each appears in the weight inspector with a shape and a plain note. None should
     silently vanish.

## C. Exports (10 minutes)

11. **Export PyTorch** for a canvas using several branching blocks.
    - **Expect:** the file runs (`python model_pytorch.py`) and prints the shape you saw on the
      canvas. Only the classes you actually used appear at the top.
12. **Export Keras** for the same canvas.
    - **Expect:** a refusal that names the block, says why, and points at PyTorch — not a file that
      quietly does something different. Remove the branching blocks and it should export and run.
13. **Export ONNX** from a trained model.
    - **Expect:** a checked `.onnx` downloads; loading it in onnxruntime gives the same answer as
      the app for one picture.
14. Quick (offline) export with the backend stopped.
    - **Expect:** the plain subset exports; anything needing a class refuses with "start the
      backend".

## D. Spreadsheet models (15 minutes)

15. Train on a real `.csv`: pick the answer column, once as a **category**, once as a **number**.
    - **Expect:** the canvas blocks you placed are used; picture-only blocks are listed as skipped
      *with the reason*; weights and a recipe are saved.
16. Label a **new** CSV in 🔎 Use my model, with the columns in a different order and one extra.
    - **Expect:** your rows come back with the answer filled in, matched by name; missing learned
      column stops the run and names itself; blank cells and never-seen words are flagged.
17. Change the canvas after training, then label again.
    - **Expect:** it still works (the run rebuilds from the saved recipe), or it refuses and says
      the parameter count differs — never a silently wrong answer.
18. Number answers: put a row far outside the trained range.
    - **Expect:** it is flagged as outside the range, not presented as confident.

## E. Pictures in, pictures out (10 minutes)

19. Predict on a folder/ZIP of your own pictures, with **copy into one folder per label** on and a
    confidence threshold set.
    - **Expect:** a CSV with best guess, confidence, next two guesses, `needs_review`; copies sorted
      into label folders plus a review folder; **your originals untouched**.
20. Try a **TIFF**, an animated **GIF**, a multi-page TIFF and an **iPhone HEIC**.
    - **Expect:** all read; animated/multi-page use the **first frame**; HEIC works only with
      `pillow-heif` installed, and when it is missing the app names the plugin instead of failing
      quietly.
21. Try a `.pdf`, an `.svg` and a video file in the picture upload — and a `.xlsx` there too.
    - **Expect:** a plain refusal that says what to do instead (the `.xlsx` one points at the
      spreadsheet upload, which does read `.xlsx`); export as `.png` for the vector/video cases.

## F. The new toolbox (5 minutes, eyes only)

22. Look at the toolbox and the Guide.
    - **Expect:** eight colour-coded families, each with one plain sentence; the same colour on the
      drawer, the canvas node and the settings panel; the Guide's legend matches.
23. Load each of the six new presets (**Bottleneck ResNet**, **MobileNetV2 Mini**,
    **Attention CNN**, **Noise-Hardened Starter**, **Grow-Back Decoder**, **GroupNorm Steady**) and
    train one of them for 2 epochs.
    - **Expect:** shapes and the parameter count look like the canvas said; it trains.

## G. Two computers (30 minutes, only if you have them)

24. LAN groups: find, join with an invite code, sync messages and a file; then turn on automatic
    sync with one saved address.
    - **Expect:** encrypted sync works while the app runs; unread counts and search behave; the
      file-safety label appears for a filename that can run programs.
25. LAN training (`CNNBUDDY_LAN_TRAINING=1`) on 2 machines with a model that uses the new blocks.
    - **Expect:** it either trains or refuses with a reason — the new blocks have their own limits
      here (fewer filters, smaller strides, odd kernels up to 9).
26. Windows: the tray "keep running after closing the window", then Quit.
    - **Expect:** automatic sync keeps working while the window is closed.

## H. Packaging (the gate that decides whether this can be sold)

27. Build the Windows installer on a real PC (`scripts/build-standalone-windows.ps1`).
    - **Expect:** it builds, installs, and starts. **It is unsigned**, so Windows SmartScreen will
      warn — that is expected and is the reason stage 3 exists.
28. Check auto-update.
29. Upload a **real Excel `.xlsx`** as a spreadsheet: one with two sheets, a date column, a
    formula column and a boolean column (plus a plain `.csv` control).
    - **Expect:** the first sheet arrives as a spreadsheet dataset (the second sheet is not read —
      the FAQ says so); dates show up as text like `2024-05-01`, never as Excel's serial numbers;
      formula cells show the value Excel last displayed; old `.xls` and password-protected files are
      refused with Save-As instructions.
30. On a machine **with PyTorch**, export a trained spreadsheet model (`Export PyTorch` with a
    `csv:` dataset), then run the generated `table_model.py`: first with the original file, then
    with a new CSV via `--predict`.
    - **Expect:** it trains on exactly the held-back split (same numbers CNNbuddy reported), saves
      `table_model.pt`, and labels the new file with confidence/second-guess/review flags;
      pointing it at a different-column or edited file refuses loudly instead of training on wrong rows.
31. Open My Agent, add a small text file, then look at `backend/data/knowledge_pack.json`
    (or the app data folder) in a text editor, and list the folder.
    - **Expect:** the file starts with `{"format":"cnnbuddy.encrypted-local-state.v1"...` and does
      **not** contain your document's text; a `knowledge_pack.json.key` sits beside it
      (DPAPI-protected on Windows, owner-only permissions on other systems). Deleting the
      `.key` and reopening makes the app refuse with
      "key is missing" and leaves the file untouched (restore the key to continue).
32. Relay smoke test, two processes on one machine: start `python -m app.relay --port 8899`
    in a terminal, then (with a group created) call relay push from one store and relay
    pull from another the way the backend does — or wait for the UI that will.
    - **Expect:** messages sync through `http://127.0.0.1:8899`; the relay's terminal
      prints no message text and keeps no log; a pull with a wrong token is refused;
      stopping the relay makes pulls fail with "could not be reached" and changes
      nothing locally. Across the real internet (public relay + TLS) is a later gate,
      not claimed until it runs.
33. Licence flow, all on this machine: `python -m app.licensing keygen --out k.key`,
    then `issue --key k.key --serial TEST-001 --machine this-machine --out l.json`,
    install `l.json`, run `status`, then edit one character of `l.json` and `verify` again.
    - **Expect:** status shows the masked serial and "this computer"; the edited file is
      refused with "signature does not match" and the installed licence is unchanged;
      deleting the installed file returns the app to free mode (nothing breaks).
    - **Expect:** there isn't any. That is a known gap, not a bug.

34. **Real-internet hole punch (the gate Wave 1 item 5 is not allowed to claim early).** On two
    machines in different places (not the same Wi-Fi, ideally different ISPs), create a group on A,
    join on B, start `python -m app.relay` where both can reach it (a public VPS with an open UDP
    port — the STUN answer and the punch share that port number), then call `sync_real` on both.
    - **Expect:** both report `path: "direct"` and the conversation appears on both within a
      second or two; the relay's terminal shows only the small rendezvous publish/fetch, not the
      messages themselves during the direct phase.
    - If either side reports `path: "relay"`: messages must STILL arrive (the relay round-trip
      runs either way — that is the fallback working, not a failure). Note which side refused the
      punch; symmetric NATs are a known limit, and "direct failed, relay carried it" is the
      honest outcome to record here, never "broken".
    - Local-only runs (two processes on one machine, `127.0.0.1`) prove the protocol, not the
      punch: those are already covered by tests and do **not** close this gate.

35. **Username screen and message actions (Wave 1 item 6), in the app window:** with
    `CNNBUDDY_LAN_GROUPS=1`, open the groups view on a fresh data folder — the first panel must
    offer a username (3–24 characters) before any group exists. Pick one, create a group, post a
    message, and check the message header shows `@yourname` rather than a machine id; a second
    computer joining with its own username shows `@theirname` on your screen after sync.
    - **Expect:** creating a username twice is refused with a plain message; choosing a username
      after groups already exist is refused with "before creating or joining groups"; Block hides
      that author's messages on this computer only (other members still see them, and the blocked
      bar offers Unblock); Report asks for a reason and states that moderators must read it —
      nothing disappears for anyone else because of a report.

36. **Honesty ladder, rung 1 — two real PCs (different networks, ideally different locations).**
    Create a group on A, join on B, enable automatic sync with each other's address on both, post
    from A, and time how long until B shows it with `@names`. Then stop A's backend, post on B,
    restart A, and sync again.
    - **Expect:** B receives A's post in seconds (post-triggered fanout, not the interval), the
      reply carries only missing entries (watch both terminals: no full-feed resends after the
      first sync), and the restart case converges on the next sync.
    - **Record honestly:** setup time, anything that confused you, failure recovery, what an
      observer on the network can see (IPs, sizes — traffic is encrypted but not hidden). Write
      the numbers in the PR/notes; this rung's result is a paragraph, not a benchmark.

37. **Honesty ladder, rung 2 — ten machines** (ten VMs on one host counts only as "ten processes",
    and say so): same flow, one poster, measure delivery time to all nine others and whether any
    node missed the message. Record setup pain per machine and any manual intervention.

38. **Honesty ladder, rung 3 — hundreds** (many VMs/containers; note explicitly that many VMs on
    one physical host is NOT hundreds of real networks): compare against
    `python3 scripts/scale_ladder.py --nodes 100` (a labelled simulation:100/100 delivered in
    ~2.4 s,3 rounds, ~799 syncs, ~650 KB on loopback when this was written) and record the real
    numbers next to it. Nothing gets called "at scale" until rungs 1–3 have real paragraphs.

39. **Two machines, one dataset** (the Wave 3 rung): with `CNNBUDDY_LAN_GROUPS=1` on both,
    contribute a CSV from computer A choosing a license and purpose, sync messages, and on computer B
    open the Group dataset panel — the pin must verify against the same bytes, consent must count the
    file, and the scores table must show both members identically. Raise a dispute from A with a
    reason; on B (a moderator) it must appear only in the dataset panel, never in chat, and a dismiss
    must clear it on both computers while a later flag reopens it. Press **Write local copies** on B
    and confirm the written file's SHA-256 matches A's receipt and that the CSV appears in the app's
    csv folder as `csv:group-…`. Record what each step felt like, including any step that needed the
    same key material twice (that is a real finding, not a nuisance).

40. **Two machines, one job** (the Wave 4 rung 1 gate): with `CNNBUDDY_LAN_GROUPS=1` on both,
    share a file from computer A and submit a job (say 8 tasks), then on computer B press "Sync
    messages" and "Sync shared files". Try **Run tasks now** *before* syncing files: B must refuse
    and name the missing file — it must never guess at bytes it does not have. After syncing, switch
    on worker consent while B is idle and run again: B claims only unclaimed tasks over its verified
    copy. Back on A, open the job's tasks and spot-check at least two outputs against your own
    sha256 of that byte-range; the effort table must read identically on both computers; running the
    tasks twice must show duplicates as "recorded, not paid"; and none of it may appear in chat.
    Record what the consent/idle wording felt like and whether any step needed the same key material
    twice (that is a real finding, not a nuisance).

41. **Two machines, one training run — including a poisoned update** (the Wave 4 rung 2 gate): with
    `CNNBUDDY_LAN_GROUPS=1` on both, start a run from A, post round 0's checkpoint, and confirm B
    *cannot* advance the chain until someone other than the submitter posts a spot-check verdict.
    Have B deliberately declare metrics that do not match a re-evaluation (e.g. accuracy 0.90 while
    measuring 0.55): the verdict must be a signed refusal naming `declared-vs-measured` with both
    numbers, the checkpoint must vanish from the chain on BOTH machines, and the round must accept an
    honest re-submission. Then post an honest round, skip a round with a signed close (stragglers
    named), confirm a late arrival for the sealed round becomes a stale orphan on both machines, and
    restart A's app to verify the chain, verdicts and closes reload exactly. Record the wording of
    every refusal and whether anything in the flow needed the same key material twice.

---

### What is deliberately *not* on this list

- Anything the tests already prove in pure Python: the table reader and its caps, the table planner,
  prediction job bookkeeping, image-format refusals, the shape simulators agreeing with each other,
  the exporters' refusals, and LAN group crypto/limits.
- Anything that does not exist yet and is labelled as such in the app: Inception, U-Net with skips,
  transformers, LSTM/GRU, freezing layers, distillation, pruning, ensembles, hyperparameter sweeps,
  TFLite/CoreML export, OCR, video.

If a line fails, the interesting part is the **exact message** — most of this branch was written so
that a refusal names the block, the reason and the way forward. A wrong answer with no message is
the serious kind of failure; please report that first.

## 42. Large-group adapter gossip (manual, 3-5 machines) — OPEN

Real fine-tuning in a large group, not the simulation: small signed
adapter artifacts gossip over the feed and merges stay low-frequency
(the capacity arithmetic and its honest limits live in
GROUPS_AT_SCALE section 7, labelled simulation — this checklist is the
real rung).

- [ ] 3-5 machines join one group; at least two members post adapter
      artifacts (genesis parents), each with a rank, alpha, steps and a
      64-hex weights hash the others can actually verify.
- [ ] Every member's adapter list and pending merge plan match — byte
      identical — after the artifacts have gossiped (tail-sync delivery).
- [ ] One member pins a merge over the plan; every other member sees the
      same sorted inputs and the same merged output hash, and can re-run
      the merge over the same artifacts and get that same hash.
- [ ] The merged artifact becomes the new genesis for a follow-up adapter
      on at least two members (lineage over two rounds).
- [ ] The recorded bytes match GROUPS_AT_SCALE section 7 for the actual
      sizes used, or the section's assumptions are corrected to match
      reality.
- [ ] No price, wallet, currency or leaderboard appears anywhere in the
      adapters panel, the FAQ or this section.

## 43. From-scratch session into the chain (manual, 2 machines) — OPEN

The flagship end-to-end proof: train small, land tamper-proof.

- [ ] Two computers coordinate a shared-training session with a group id
      bound into the invite; the invite shows the same target group on
      both computers, and stripping the group from a copied invite breaks
      its signature.
- [ ] The session finishes; the coordinator's status shows the posted
      checkpoint (run created, round 0, weights hash + held-out
      accuracy) — or a named refusal, never a silent skip.
- [ ] On the OTHER computer: fetch the weights (model route), run the
      measure endpoint — the numbers come from a real held-out pass — and
      spot-check; the verdict lands and round 1 becomes postable.
- [ ] Attempt round 1 before the verdict: refused by the accept gate,
      with the gate's wording on the session.
- [ ] Restart the coordinator: chain, verdicts and bridge state reload
      exactly (all state lives in the signed feed).

## 44. Measurement hook (manual, real weights) — OPEN

- [ ] On a computer WITH PyTorch and the dataset: the measure endpoint
      returns {accuracy, loss} from an actual held-out pass over the
      saved weights, and a spot-check using those numbers accepts within
      the declared bands.
- [ ] On a computer WITHOUT PyTorch (or without the weights file): the
      endpoint refuses BY NAME, and the spot-check can only become
      "spot-check incomplete" — no invented number anywhere.
- [ ] Hand-edited or foreign weights file: named refusal (not a
      rebuildable CNNbuddy bundle), nothing posted.

## 45. 4B open-base fine-tune (manual, GPU required) — OPEN

Recipe 3 of docs/LAB_RECIPES.md — documentation of the intended run,
never claimed by the app:

- [ ] On hardware this repository does not provide (GPU + a downloaded
      open-weights ~4B base model + the group's curated dataset): train
      LoRA adapters, post them as signed artifacts with parent lineage,
      spot-check rounds into the chain, merge low-frequency, and verify
      the merged output hash by re-running the merge on a second
      machine.
- [ ] Record the held-out numbers per accepted round and confirm a big
      regression is refused by the bands.
- [ ] If any step cannot run, the recipe's honest status stays as
      written — do not edit the docs to claim a run that did not
      happen.

## 46. Desktop agent tools and coding workspace — OPEN

Use a disposable project folder and a non-administrator account. The command
runner is **not a sandbox**: any approved executable runs as your current user
and can access files outside the project, use the network, or start other
programs. Do not approve commands you do not understand. No command side effects
are covered by workspace undo.

- [ ] In the Windows desktop app, open **LLMs & Agents → Local coding
      workspace**. Confirm the browser app (outside the desktop shell) shows a
      desktop-only notice and never opens a folder chooser.
- [ ] Choose a small disposable local project folder. Confirm recognized
      UTF-8 text files appear, while common secret names/extensions, protected
      system/app-data locations, dependency folders, symlinks, binary files,
      and files over 1 MB are not readable. In a normal file, try adding a
      test-only fake credential pattern and confirm the local heuristic blocks
      the proposed write without displaying the matched value. This scanner is
      not complete protection; do not use real secrets for this test.
- [ ] Try a drive root, the user profile, Windows/AppData, Program Files, and
      a UNC network share. Each must be refused before file contents are shown.
      A harmless file with an unusual Windows-invalid name must not break the
      file list.
- [ ] Edit one source file. Cancel the separate native confirmation and verify
      the original bytes are unchanged and no undo point appears. Repeat and
      approve; verify only that file changes and an encrypted local restore
      point appears. Restart CNNbuddy, reselect the project, and undo. A UTF-8
      BOM/CRLF file must restore byte-for-byte. Edit the file externally after
      an approved write; undo must refuse instead of overwriting the newer work.
- [ ] Run a harmless command such as `python --version` from the selected
      project. Confirm the native prompt shows the executable, each separate
      argument, working directory, executable SHA-256, current-user privileges,
      output cap and timeout. Cancel once and verify it never starts; approve a
      second run and verify the version appears. CNNbuddy starts the selected
      executable with `shell: false` and requests no elevation; if you explicitly
      select a shell program, it can interpret its
      own arguments. Any approved program can still access outside the project.
- [ ] In a disposable test script, verify cancellation stops a running command
      where the OS permits; a command that exceeds two minutes is stopped; and
      output is capped at 256 KiB. Any side effects made before cancellation or
      timeout remain. Do not use a destructive or network command for these
      checks.
- [ ] Confirm My Agent has no file-reading or command-running tool: asking the
      model to inspect or execute project code must not grant access. Leave the
      workspace screen, return, and confirm the folder grant is gone. Reload the
      desktop page and confirm the grant is revoked.
- [ ] Train a small custom image model and confirm My Agent reports a matching
      CNNbuddy model. Rename one class folder without changing the number of
      classes; status and prediction must refuse the stale weights until the
      model is retrained, because the output-index-to-label mapping changed.
      An older metadata sidecar without the class-label digest must fail closed.
- [ ] In My Agent, confirm the sandbox-browser skill is off after launch and
      reload. Turn it on for one session, request a public HTTPS page, and deny
      one navigation. Approve another; verify the browser is a separate
      temporary window with no normal-profile sign-in, cookies, file chooser,
      permission prompts, or downloads. Confirm page text is labeled
      **UNTRUSTED** and stays local unless you separately approve sending it to
      the selected chat provider.
- [ ] Try a safe click, text-field fill, and form submission in a test page;
      each needs its own native approval and cancellation must do nothing.
      Password/file inputs are not fillable and forms with file controls are
      refused. Attempt `http:`, `file:`, `data:`, `blob:` main-frame, localhost,
      private-network, and public-to-private redirect destinations; they must
      be blocked. DNS checks reduce but do not eliminate browser/DNS-rebinding
      risk.
- [ ] Repeat the file, dialog, command, cancel, and browser checks in the
      packaged Windows installer. Linux unit tests do not prove Windows
      `safeStorage`, process-tree cancellation, native-dialog, or OS permission
      behavior. Do not mark the real-Windows gate complete until those runs are
      recorded.

## 47. Local Ollama and supported GGUF import — OPEN

Use a current Ollama installation, a trusted GGUF v2 or v3 from a source you
trust, and a disposable model setup. CNNbuddy checks only a bounded header;
Ollama parses/runs the model. A model can still exploit parser/runtime bugs or
consume resources. The RAM and disk figures are rough preflight estimates, not
a guarantee of GPU/VRAM fit, available context length, useful speed, or safe
behavior. The disk figure measures the volume holding CNNbuddy's staging folder;
Ollama may use a different volume, whose free space must be checked separately.

- [ ] Start Ollama on this computer and choose **Local (Ollama)** in My Agent.
      Refresh models and verify only the local model list appears; entering a
      remote/LAN URL must be refused before a request is made.
- [ ] Select a trusted small GGUF. Confirm v2/v3 header check, estimated RAM,
      available RAM (or an explicit unknown), and the disk requirement appear.
      If the estimate does not fit, import is disabled. Change the Ollama port
      and confirm CNNbuddy requires a fresh preflight before enabling import.
- [ ] Select a disposable test GGUF and cancel the explicit import confirmation.
      Verify no blob/model is created in Ollama and the source remains selected
      only in the UI. Approve a second import and verify the model appears in
      Ollama with a `cnnbuddy-gguf-<full SHA-256>` name, CNNbuddy provenance,
      and is selectable for local chat. CNNbuddy's temporary staged copy should
      be removed after the request; Ollama may retain its own model data.
- [ ] Verify network/process logs show the GGUF bytes went only to the explicit
      loopback Ollama server, not the cloud chat provider. Check that the local
      provenance receipt records the hash/version but not the original filename
      or source path. A repeated import of the same hash must not overwrite an
      unrelated Ollama model with the same generated name.
- [ ] Try a fake/non-GGUF file, unsupported GGUF version, malformed count, and a
      file over the supported size. Each must fail with an actionable error
      before Ollama creates a model. Try a low-space and low-RAM situation on a
      disposable machine/VM; the backend must recheck the requirement at import,
      not trust the UI's earlier estimate.
- [ ] Confirm CNNbuddy does not accept arbitrary `.pt`/`.pth` files as GGUFs,
      does not run a shell importer, and does not claim the importer directly
      executes GGUFs itself. A GGUF remains third-party code/data consumed by
      Ollama; stop if the source is not trusted.
- [ ] Record Ollama version, OS, GGUF source/model/version, file size, the RAM
      and disk estimate, actual result, and any error. Until this run succeeds
      on real hardware, compatibility and resource estimates remain unverified.
