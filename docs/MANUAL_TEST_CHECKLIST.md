# The one manual test list

Everything on this branch that a sandbox cannot prove. This workspace has **no PyTorch, no
Pillow, no browser and no second computer**, so a large amount of work here is verified only by
pure-Python tests, by the two shape simulators agreeing with each other, and by reading the code.
That is not the same as watching it run.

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
21. Try a `.xlsx`, a `.pdf`, an `.svg` and a video file.
    - **Expect:** a plain refusal that says what to do instead (save as `.csv`, export as `.png`).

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
    - **Expect:** there isn't any. That is a known gap, not a bug.

---

### What is deliberately *not* on this list

- Anything the tests already prove in pure Python: the table reader and its caps, the table planner,
  prediction job bookkeeping, image-format refusals, the shape simulators agreeing with each other,
  the exporters' refusals, and LAN group crypto/limits.
- Anything that does not exist yet and is labelled as such in the app: Inception, U-Net with skips,
  transformers, LSTM/GRU, freezing layers, distillation, pruning, ensembles, hyperparameter sweeps,
  TFLite/CoreML export, code export for spreadsheet models, `.xlsx` reading, OCR, video.

If a line fails, the interesting part is the **exact message** — most of this branch was written so
that a refusal names the block, the reason and the way forward. A wrong answer with no message is
the serious kind of failure; please report that first.
