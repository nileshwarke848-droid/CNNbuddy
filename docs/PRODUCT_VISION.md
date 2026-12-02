# CNNbuddy's next direction — vision and staged plan

This page records the product direction discussed on 2026-11-30. It is a **proposal and roadmap**, not a claim that these features already exist. The current app's real features and limits remain in [What CNNbuddy can do](./WHAT_IT_CAN_DO.md) and [What's missing](./WHATS_MISSING.md).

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

The first step should be to use **My Agent** with an existing provider the learner chooses (currently it can use an OpenAI-compatible provider with the user's own key or a local Ollama server). Explain account/key setup, possible provider charges, which prompts/documents leave the computer, and how to switch the optional knowledge pack off. For a local model, teach the user to check the model download size and available RAM/VRAM before installing; the app must not promise that any model fits or runs at a useful speed on every computer.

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

Today CNNbuddy has a local visual picture-model builder and trainer, an agent feature that can use existing AI models, experimental local-network features, a browser-based app, and an optional Windows desktop shell. New projects now start with an empty canvas and no dataset selected; starter CNN presets and built-in sample datasets remain optional user choices. Users must confirm they have permission and authorize each local file import; imported copies are stored in CNNbuddy's local app data, and image or CSV examples are read by batches during training (CSV feature scaling is calculated from the training split first). Training now bounds CPU threads (1–4), batch size (128 maximum), epochs (100 maximum), and estimated model size (5 million parameters maximum); these are workload limits, not a guarantee against overheating or hardware failure. The app also has a two-workspace chooser and an LLM & Agents page that separates the existing My Agent feature from future from-the-beginning training. It does **not** yet provide general table/text/audio model-building workflows, a polished all-in-one desktop installation, an internet-wide 10,000-computer training group, or a way to train a frontier LLM from scratch. Check [What's missing](./WHATS_MISSING.md) for the project's current verification notes.
