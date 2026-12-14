# CNNbuddy's next direction — vision and staged plan

This page records the product direction first discussed on 2026-11-30; the pricing section and the stage table below were added on 2026-12-02. It is a **proposal and roadmap**, not a claim that these features already exist. The current app's real features and limits remain in [What CNNbuddy can do](./WHAT_IT_CAN_DO.md) and [What's missing](./WHATS_MISSING.md).

## The vision, in plain English

CNNbuddy should grow from a visual tool for small picture-recognition models into a beginner-friendly workshop for building and using many kinds of AI. The guiding experience should be: **choose what you want the AI to do, bring the examples you want it to learn from, and let CNNbuddy guide you to a suitable model and training method.** It should have two clear places to start:

1. **Small–Mid Models** — build and train practical models on your own computer. Keep the current picture tools, then add data in tables, text, and audio.
2. **LLMs & Agents** — work with text-focused AI models, make reasoning and coding assistants, and eventually offer two clearly separate choices: use an existing model, or experiment with training a model from the beginning.

The second area is a future direction, not something the current app can already do. It should not appear to be ready until its features are implemented and tested. CNNbuddy should keep explaining what runs locally, what uses an outside provider, what data is sent, and what computer resources are needed.

A polished **Windows desktop app** is the first desktop target. The existing browser app should continue to work; the desktop app should make installing, opening, updating, and closing CNNbuddy feel like one coherent experience.

## What “models for many kinds of things” can mean

Different information needs different tools. There is no one model design that automatically works for every task. A sensible first expansion is:

- **Tables:** predict a category (for example, which kind of customer this is) or a number (for example, an estimated delivery time) from spreadsheet columns.
- **Text:** sort or label text (for example, support messages by topic), and later use existing language models for chat and writing tasks.
- **Audio:** begin with manageable tasks such as classifying short sound clips; add speech-to-text or other tasks only when the needed models, downloads, and computer requirements are handled clearly.
- **Pictures:** keep and improve the existing image-model tools.

For each new kind of information, the app needs the right example-file format, a preview and data checks, a suitable model, useful training results, and a way to save or export the result. “Bring data and it can do anything” is an inspiring goal, but data alone does not make every task possible: the model design, labeled examples, computer power, and task-specific checks matter too.

**The file does not decide the job by itself.** Before training, the user must choose the result they want (for example: recognize objects, create new pictures, sort text, or generate text). CNNbuddy should then select or explain the matching model and training recipe. An image classifier and an image generator use different learning methods. A text LLM uses a different design from a CNN. Supplying coding and reasoning examples does not automatically turn an image CNN into an LLM, but a future language-model workspace could use those examples to train or customize a suitable language model.

**Do not put training datasets inside the standalone installer.** Keep the installation focused on the app and its engine. Users can bring their own data; any optional built-in sample datasets should be downloaded only if the user chooses them. The current app already downloads its built-in picture datasets on demand rather than bundling them in the app.

## LLM choices the future mode should explain

An **LLM** is a large AI model that works mainly with text. When that area is ready, show two distinct paths rather than mixing them together:

- **Use an existing model:** connect to a supported local model or an outside AI provider, then configure an assistant. Explain setup, cost (if any), privacy, and whether the conversation or documents leave the computer.
- **Train from the beginning:** learn and experiment with a small language model, with honest time, data, and hardware estimates. This is not the same as building a leading commercial chatbot. Training a useful large model from the beginning is far beyond an ordinary PC and requires substantial data, specialist engineering, and a large amount of computing power.

A later middle step could be **customizing an existing model** with carefully chosen examples. This is different again: it changes or guides an existing model rather than creating its entire learned knowledge from zero. It should be offered only with clear limits and a simple way to compare its results.

A reasoning or coding agent is not just a model with a new name. It also needs instructions, tools, permission checks, testing, and safeguards so it does not take unwanted actions. Keep any tool-using agent under the user's control.

### Beginner path and model choices (status)

The first step should be to use **My Agent** with one of its current choices: OpenAI with the learner's own key, or Ollama running on this PC (the local option is loopback-only). Explain account/key setup, possible provider charges, which prompts/documents leave the computer, and how to switch the optional knowledge pack off. For a local model, teach the user to check the model download size and available RAM/VRAM before installing; the app must not promise that any model fits or runs at a useful speed on every computer. Other providers, direct GGUF execution inside CNNbuddy, and using CNNbuddy-trained CNNs as chat models are later work, not current features. GGUF files can be imported to local Ollama through the bounded, user-confirmed path, but live Ollama compatibility remains unverified.

A later, beginner-friendly router could let the user select “quick decision,” “private local answer,” or “strong hosted answer,” then compare a small decision model, a local language model, and an outside LLM. This routing/decision-model builder is a future idea, not a current CNNbuddy feature. Start with focused table/text/audio workflows and small decision models before broad model-training promises. Keep “use an existing model” distinct from “train from scratch”; neither small-model training nor from-scratch LLM training is currently a general learner workflow.

## Shared-computer ambition: what is realistic

The long-term idea of people contributing computers and data to one project is worth exploring, but **10,000 members does not mean the power of 10,000 computers is available all at once**. Members may be offline, have very different hardware, slow connections, or be unable to keep private data on their computers. A large group also needs ways to coordinate work, verify results, handle failures, protect data, and prevent harmful or misleading contributions.

For large language-model training, computers that constantly need to exchange updates can be slowed dramatically by ordinary internet connections. Many home computers together therefore cannot be assumed to train a frontier (top-of-the-industry) model efficiently, or to make one better than a commercial model. CNNbuddy must not promise it can beat a named model, including “ChatGPT 5.5,” based only on a member count. That would require real training runs, carefully measured results, and independent comparisons—and may not be achievable with a volunteer group.

More realistic early group jobs could include:

- Run separate tests or model experiments and share the measured results.
- Process or review data that people have explicitly chosen to contribute.
- Run independent predictions or other jobs that do not need constant computer-to-computer coordination.
- Explore small-model training or model customization on a trusted network before attempting internet-wide coordination.

The current group features are **home-network only** and opt-in. They are not an internet-wide compute group. A resource-aware task-scheduling algorithm now has a reproducible 1,000-PC simulation, but it is not connected to live LAN workers; the current LAN training remains CPU-only and requires participating processes to be running. See [the group-compute simulation notes](./GROUP_COMPUTE_SIMULATION.md). Any future public group system would need a separate design for secure connections, privacy and data consent, malicious or incorrect contributions, machine identity, moderation, and reliable operation. It must not quietly turn on or expose a computer to other people.

## Proposed stages

Stages are ordered to reduce risk. They are goals, not promises or fixed dates. Keep the existing features working while each step is built and tested.

### Stage 1 — agree on the experience and make Windows desktop feel finished

- [x] Keep CNN Maker and today's Small–Mid features available.
- [x] Add a clear starting screen for **Small–Mid Models** and **LLMs & Agents**. Show which tools are ready and which are planned.
- [x] Give the LLM area a clear existing-model route to My Agent and mark from-the-beginning language-model training as a future goal.
- [x] Make the Windows window size fit smaller screens better and give startup errors a clearer, branded explanation.
- [x] Start a standalone Windows packaging path: add a build script/workflow that bundles the desktop window, web screens, Python runtime, and CPU AI engine, and keep writable project data outside the install folder.
- [ ] Complete and verify a successful installer build and install on real Windows computers before calling it ready.
- [ ] Improve first launch, start/stop behavior, update path, and help for backing up projects.
- [ ] Make it clear where files are stored and when the app needs internet access.
- [ ] Test the desktop app on real Windows computers, not only as a successful software build.

### Stage 2 — expand Small–Mid beyond pictures

- Add a guided table workflow, including a preview, choosing what to predict, basic data checks, training, and understandable results.
- Add a guided text workflow for a carefully chosen first task, such as sorting text into categories.
- Add a carefully chosen audio workflow, starting with short sound-clip classification if it fits the supported libraries and computer requirements.
- Keep image projects working, and make it easy to tell which type of project is open.
- Add each data type in a testable step; do not suggest every possible task is supported just because a file can be uploaded.

### Stage 3 — make using existing language models approachable

- Add an LLM area that can use existing local models and, where the user chooses, outside providers.
- Show model requirements before download or use, including disk space and expected computer needs.
- Create and test simple chat, reasoning, and coding-assistant setups with explicit user approval before they use tools or change files.
- Explain what is sent to a provider and what stays on the computer. Do not send private documents without a clear user choice.

### Stage 4 — safe model customization and small from-the-beginning experiments

- Explore a beginner-friendly way to customize suitable existing models, with side-by-side tests against the original.
- Separately explore training a small language model from the beginning as an educational experiment. State clearly that this will not produce a frontier chatbot.
- Publish repeatable test results and hardware/data requirements before describing either feature as ready.

### Stage 5 — carefully test shared work across computers

- First prove a useful task across a few real computers on a trusted network.
- Measure the time saved, setup difficulty, failure recovery, privacy, and whether the combined result is actually better.
- Only then investigate internet-wide contributions. Use tasks that tolerate computers joining and leaving, and design explicit consent, identity, security, and review before accepting data or model results.
- Treat 10,000-member capacity or frontier-model competition as research goals that need evidence—not product promises.

## Why someone would pay (added 2026-12-02)

A teaching tool is worth sharing freely; people pay when software does a job they would otherwise pay a person or a cloud service for. The gap CNNbuddy had was that it could **train** a model but not **use** one: the journey ended at "you trained it… now what?", and export produced Python code a beginner cannot run.

**Closed first:** 🔎 **Use my model** — batch prediction on the user's own pictures, producing a CSV spreadsheet (best guess, confidence, next two guesses, needs-review flag) and an optional copy of the pictures sorted into one folder per label. It runs locally, copies rather than moves, refuses to guess when the canvas and saved weights disagree, and shows an error instead of invented results if the engine is offline. See [What CNNbuddy can do](./WHAT_IT_CAN_DO.md).

**Closed second:** 📊 **real spreadsheet models** — the CSV path used to be a dead end (the canvas was ignored, the weights were not saved, 🔎 Use my model refused CSV). It now reads word columns as well as numbers, lets the user pick the answer column and whether the answer is a **category** or a **number**, builds the network from the canvas blocks that make sense for a row of numbers (listing the picture-only ones it skipped, with the reason), **saves** the trained weights next to a recipe of their exact shape, and labels a new CSV afterwards — columns matched by name, review flags on rows with gaps or never-seen words, and an "outside the range it learned from" flag for number answers. Code export and `.xlsx` reading closed in code (2026-12-08 — both still owe a real-machine pass). The printable report was **removed from scope by decision (2026-12-08)**.

**The sellable claim** is therefore: *"point it at your own files and get answers, on your own computer, without uploading anything."* Privacy plus batch work plus no coding is the combination worth money; any one of them alone is not.

### What people would pay for next, in order of who has a budget

1. ~~**Real table/spreadsheet models**~~ — **built** (2026-12-02, in code; still needs a real PyTorch run on the owner's machine). Predicts a category *or* a number from CSV columns, uses the canvas, saves the weights with their exact recipe, and labels a new spreadsheet through 🔎 Use my model. Code export and `.xlsx` input are now built in code (2026-12-08, Wave 0 of docs/MASTER_PLAN.md). The printable one-page report was dropped by decision the same day.
2. **A one-page report** — accuracy, what it confused with what, and examples it got wrong, printable. People pay for artifacts they can hand to a boss, client, or examiner.
3. **Saved recipes / repeat runs** — the same model and settings on a new folder every week. Repeat use justifies charging more than once.
4. **Text sorting** — label support messages, reviews, or tickets by topic.
5. **Classroom and team packs** — a teacher machine handing a task to student machines over the existing LAN features and collecting results. Schools have budgets.
6. **Human support** — setup help and "why is my model bad" reviews. No new engineering, real money.

### The gate that must be cleared before charging anyone

- An installer **proven on a real Windows PC** (the build script has never produced and run a real `.exe`).
- **Code signing** (a publisher certificate, roughly $100–400/year) so SmartScreen does not frighten people.
- **Automatic updates**, plus a repair path that never touches user projects (designed in this document, not built).
- **Licence clarity.** The repository is MIT, so anyone may repackage and sell it. Keep the core open and charge for signing, updates, convenience and support, or move paid parts to a separate licence — but decide deliberately, and protect the *name*, which MIT does not.
- **Feature gating keys**, if anything is locked, with the honest understanding that local checks can be defeated; gating serves honest customers, not fortress-building.
- **Payments and tax** — a provider account (a merchant-of-record service such as Paddle or Lemon Squeezy handles sales tax for a solo seller; Stripe does not), plus the owner's own banking and tax setup. None of this is code, and no code change creates revenue.
- **A live website** with a download and a buy button. The `website/` draft is not deployed; deploying needs accounts and explicit authorization.

### Pricing shapes worth considering (options, not forecasts)

- **Free:** everything the app does today, generously — it is the marketing.
- **Pro, one-time ($29–79):** batch prediction, table models, reports, automatic updates. One-time is easier to sell than a subscription when there are no server costs.
- **Subscription ($5–15/month):** only if servers are run or new value ships continuously.
- **School/site licence ($99–499/year):** often the easiest real money in this space.
- **Setup/support:** fixed-price onboarding or hourly.

### Delivery order agreed on 2026-12-02

| Stage | Work | Who |
|---|---|---|
| 0 | Build and run the Windows installer on a real PC; report what breaks | Owner (needs a real machine) |
| 1 | 🔎 Use my model — batch prediction, spreadsheet export, sorted copies, review pile | **Done in code; still needs a real PyTorch run** |
| 2a | Real table models from CSV (categories and numbers), saved weights, spreadsheet labelling in 🔎 Use my model | **Done in code; still needs a real PyTorch run** |
| 2b | Global Average Pooling + SE channel attention, TIFF/GIF/HEIC picture input | **Done in code; still needs a real PyTorch run** |
| 2c | One-page printable report, spreadsheet code export — report **dropped by decision (2026-12-08)**; spreadsheet export and `.xlsx` input **built in code** (Wave 0, both owe a real-machine pass) | Done in code |
| 2.0 | The CNNbuddy 2.0 roadmap (smart block library, canvas, inspector, assistant, validation, comparison) — audited item by item in [ROADMAP_2_AUDIT.md](./ROADMAP_2_AUDIT.md) | Audited; ordered list of work at the end of that page |
| 3 | Licence keys, pricing page, signing certificate, automatic updates | Owner + agent |
| 4 | Text sorting, classroom packs | Later |

Cheapest validation before building further: ask 5–10 people who actually have one of these jobs what they would pay and what they use now. Ten honest answers beat a month of guessing. **No revenue is promised or implied by anything in this document.**

## What success should look like

- A first-time user can pick the right starting area without knowing AI jargon.
- Each supported data type has a working end-to-end example: load data, check it, train or use a model, understand the result, and save/export the work.
- The Windows desktop app can be installed and started without manually juggling terminals or server windows, with understandable recovery steps when something goes wrong.
- Users can tell which features are ready, experimental, or only planned.
- Privacy, computer requirements, and limits are visible before users commit their data or time.
- Group-compute claims are backed by published tests on real machines, not by the number of people who joined.

## Safe app-protection approach

A lightweight check can help notice that installed CNNbuddy files have changed, but it is not a full antivirus and cannot make software impossible to edit. A trustworthy check depends on a signed release (a publisher identity Windows can verify) or a separately protected reference copy. A hash list stored beside the app is not enough by itself, because someone changing the app could change that list too.

The safe approach is to warn the user, avoid running a release that fails verification, keep their projects and datasets untouched, and offer repair from a verified installer or backup. The app should not uninstall itself, punish a user with a two-day lockout, or silently rewrite their work. Those actions can destroy data or block legitimate changes, and they do not prove the computer is free of viruses. A real Windows antivirus is a separate security product and cannot be honestly promised as a tiny add-on to CNNbuddy.

## Current status reminder

Today CNNbuddy has a local visual picture-model builder and trainer, **batch prediction that puts a trained model to work on the user's own pictures**, an agent feature that can use existing AI models, experimental local-network features, a browser-based app, and an optional Windows desktop shell. New projects now start with an empty canvas and no dataset selected; starter CNN presets and built-in sample datasets remain optional user choices. Users must confirm they have permission and authorize each local file import; imported copies are stored in CNNbuddy's local app data, and image or CSV examples are read by batches during training (CSV scaling factors and word lists are calculated from the training split first, so the held-back check stays honest). Training bounds CPU threads (1–4), batch size (128 maximum), epochs (100 maximum), model parameters (a 10-billion ceiling that can only be lowered), and estimated batch activations. Parameter and activation checks are workload safeguards, not a promise that every model will fit, run quickly, or avoid hardware limits. The app also has a two-workspace chooser and an LLM & Agents page that separates the existing My Agent feature from future from-the-beginning training. It now trains **spreadsheet models** (a category or a number from CSV columns, built from the canvas blocks that apply and saved with their exact recipe) and labels new spreadsheets with them. It does **not** yet provide text/audio model-building workflows, spreadsheet code export, a one-page printable report, a proven or signed all-in-one desktop installation, automatic updates, any payment or licensing mechanism, an internet-wide 10,000-computer training group, or a way to train a frontier LLM from scratch. Desktop-only sandbox-browser and coding-workspace tools are available, but the latter runs explicitly approved commands as the current user and is not a secure sandbox; neither tool grants My Agent access to project files or commands. Check [What's missing](./WHATS_MISSING.md) for the project's current verification notes.
