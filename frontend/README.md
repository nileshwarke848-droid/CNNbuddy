# frontend/ — the face you see

Plain words: the page. React + TypeScript; your browser does all drawing; it talks to the backend only via web addresses starting with `/api/`.

## Layout, one line each

| Path | What it does (plain words) |
|---|---|
| `src/App.tsx` | The boss. Holds every screen (Maker, Combiner, Game Lab, My Agent, Guide…), the top bar, the toast system, routing between views. |
| `src/index.css` | The whole visual identity: cream paper palette, walnut browns, the one gold accent. CSS variables at the top — change the vibe in 10 lines. |
| `src/components/` | Every screen and widget as its own file — `CanvasView.tsx` (the network diagram), `GuideView.tsx` (wiki), `AgentStudio.tsx` (My Agent), `CommandPalette.tsx` (`⌘K` everything-launcher), `TrainPanel.tsx`, `LayerEditor.tsx`, `GameLabView.tsx`, `VerdictView.tsx`, `GradCamView.tsx`, `CombineView.tsx` (preset snapper), `ExportDialog.tsx`… |
| `src/lib/types.ts` | Layer registry + **the code generators**: PyTorch export, Keras export, the runnable training script, the DDP export, the pipeline-parallel export (`generatePipelineTrainingScript`). This file is the app's "translator". |
| `src/lib/content.ts` | **Fallback copy** of Guide/FAQ/About for offline demo mode — must mirror `backend/app/content.py`. |
| `src/lib/agentPy.ts` | Builds the downloadable `my_agent.py` for your own agent. |
| `src/lib/registry.ts` / `simulate.ts` | Layer metadata and the TS shape simulator (mirrored by `backend/app/shapes.py` — `scripts/check_simulators.py` keeps them honest). |
| `src/lib/tools.ts` | The 100+ "tools" palette entries and their actions. |
| `scripts/quick-export-check.ts` | Offline smoke tests for the code generators — runs in CI without a backend (`npm run check:quick-export`). |
| `dist/` | The production build (gitignored). The backend serves this on :8000 in normal use. |

## Commands

```bash
npm ci                 # reproducible install (uses the lockfile)
npm run dev            # hot-reload dev server on :5173 (proxies /api → :8000)
npm run build          # type-checks + production build to dist/
npm run check:quick-export  # generator smoke tests
```

## Design rules (so the vibe stays)

- One accent color (gold). Shadows are soft and rare. Buttons look printed, not glowing.
- Every screen must work in **demo mode** (no backend) — never gate the *UI* on the backend; gate only the *run* button, with a clear reason.
- Keep vendor chunks split (`manualChunks` in `vite.config.ts`) — deploying a 900 KB blob for a CNN app would be rude.
