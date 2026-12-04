// Plain-English verdict after a training run — rule-based, no magic.
import { TrainPoint } from './types'

export interface Verdict {
  level: 'great' | 'ok' | 'warn' | 'bad'
  title: string
  lines: string[]
}

/** Verdict for a run that estimates a NUMBER (spreadsheet column), where
 *  "accuracy" is meaningless and the honest measure is the average mistake in
 *  the column's own units. */
function numberVerdict(history: TrainPoint[]): Verdict | null {
  const first = history[0]
  const last = history[history.length - 1]
  const err = (h: TrainPoint) => h.valLoss ?? h.error ?? h.loss
  const firstErr = err(first)
  const lastErr = err(last)
  const trainErr = last.error ?? last.loss
  const drop = firstErr > 0 ? (firstErr - lastErr) / firstErr : 0
  const gap = lastErr > 0 ? (lastErr - trainErr) / lastErr : 0

  if (!(lastErr >= 0)) {
    return { level: 'warn', title: 'No error was reported.', lines: ['The run finished without a usable score — check the log above.'] }
  }
  if (drop < 0.05) {
    return {
      level: 'bad',
      title: 'It is barely learning the numbers.',
      lines: [
        `The average mistake on held-back rows only fell ${(drop * 100).toFixed(0)}% across ${history.length} epoch(s), to ${lastErr.toFixed(4)}.`,
        'Check the spreadsheet first: 🩺 Check this dataset tells you which columns were used and which were ignored.',
        'Then try more epochs, a larger learning rate (0.001 → 0.01), or a wider Dense block.',
      ],
    }
  }
  if (gap > 0.35) {
    return {
      level: 'warn',
      title: 'It is memorizing rows rather than learning the pattern.',
      lines: [
        `Average mistake on training rows ${trainErr.toFixed(4)} but ${lastErr.toFixed(4)} on rows it had not seen — a ${(gap * 100).toFixed(0)}% gap.`,
        'Add Dropout, use a smaller Dense block, or add more rows. Fewer epochs also helps.',
      ],
    }
  }
  if (drop > 0.5) {
    return {
      level: 'great',
      title: `It is learning — average mistake down to ${lastErr.toFixed(4)}.`,
      lines: [
        `Down ${(drop * 100).toFixed(0)}% from the first epoch, and training/held-back errors are close.`,
        'Judge the number against your column\'s own spread: if a typical answer is 100 and the mistake is 40, it is weak; if the mistake is 3, it is useful.',
        'Now open 🔎 Use my model to label a new spreadsheet with it.',
      ],
    }
  }
  return {
    level: 'ok',
    title: `Learning, slowly — average mistake ${lastErr.toFixed(4)}.`,
    lines: [
      `Down ${(drop * 100).toFixed(0)}% from ${firstErr.toFixed(4)} in the first epoch.`,
      'More epochs (5 → 20) or a wider Dense block usually squeezes more out of a spreadsheet.',
      'Compare the mistake with the spread of your answers before trusting it.',
    ],
  }
}

export function trainingVerdict(history: TrainPoint[]): Verdict | null {
  if (history.length < 2) return null
  if (history[history.length - 1].metric === 'mae') return numberVerdict(history)
  // valAccuracy is optional in the type (older logged runs may lack it) — default to training accuracy.
  const val = (h: TrainPoint) => h.valAccuracy ?? h.accuracy
  const first = history[0]
  const last = history[history.length - 1]
  const bestVal = Math.max(...history.map(val))
  const lastVal = val(last)
  const lastAcc = last.accuracy
  const lossDrop = first.loss > 0 ? (first.loss - last.loss) / first.loss : 0
  const overfitGap = lastAcc - lastVal
  const tail = history.slice(-3)
  const flatLoss = tail.every((h, i) => i === 0 || Math.abs(h.loss - tail[0].loss) / Math.max(tail[0].loss, 1e-6) < 0.02)
  const valFalling = history.length >= 3 && tail.every((h, i) => i === 0 || val(h) <= val(tail[Math.max(0, i - 1)]) + 1e-9)

  const lines: string[] = []

  if (lossDrop < 0.05 && lastVal < 0.6) {
    return {
      level: 'bad',
      title: 'The model is barely learning.',
      lines: [
        `Loss only dropped ${(lossDrop * 100).toFixed(0)}% across ${history.length} epoch(s), and validation accuracy is ${(lastVal * 100).toFixed(0)}%.`,
        'Check dataset health first — a mislabeled folder trains garbage confidently.',
        'Then try: more epochs, a larger learning rate (0.001 → 0.01), or a deeper/wider network.',
      ],
    }
  }

  if (overfitGap > 0.25 && lastAcc > 0.85 && lastVal < lastAcc - 0.15) {
    return {
      level: 'warn',
      title: 'It is memorizing more than learning (overfitting).',
      lines: [
        `Training accuracy ${(lastAcc * 100).toFixed(0)}% but validation only ${(lastVal * 100).toFixed(0)}% — a ${(overfitGap * 100).toFixed(0)}-point gap.`,
        'Add Dropout or BatchNorm, enable 🔄 Augment, or add more images to your smallest class.',
        'Fewer epochs with early stopping also works: stop when validation flattens.',
      ],
    }
  }

  if (flatLoss && lastVal < 0.75) {
    return {
      level: 'warn',
      title: 'Training plateaued.',
      lines: [
        'The last 3 epochs barely moved. The current setup has squeezed out everything it can.',
        'Try: more filters, a lower learning rate, or enabling 🔄 Augment for your custom dataset.',
      ],
    }
  }

  if (valFalling && lastVal < bestVal - 0.05) {
    return {
      level: 'warn',
      title: 'Validation accuracy is sliding backwards.',
      lines: [
        `Best validation was ${(bestVal * 100).toFixed(0)}%, now ${(lastVal * 100).toFixed(0)}% — training longer no longer helps.`,
        'Too many epochs or too large a learning rate. Reduce epochs, or resume from the best checkpoint instead.',
      ],
    }
  }

  if (lastVal >= 0.9) {
    return {
      level: 'great',
      title: `Excellent — ${(lastVal * 100).toFixed(0)}% validation accuracy.`,
      lines: [
        'This model is ready for the Game Lab, Grad-CAM, or export to PyTorch/Keras.',
        'If you want it more robust, enable 🔄 Augment and retrain — real-world images vary more than this split.',
      ],
    }
  }

  if (lastVal >= 0.65) {
    return {
      level: 'ok',
      title: `Decent start — ${(lastVal * 100).toFixed(0)}% validation accuracy.`,
      lines: [
        `Up from ${(first.loss).toFixed(2)} initial loss to ${(last.loss).toFixed(2)} now. It is learning, just slowly.`,
        'More epochs (5 → 10) or a slightly larger model will squeeze more out of this dataset.',
      ],
    }
  }

  return {
    level: 'warn',
    title: 'Mixed picture — watch validation, not training.',
    lines: [
      `Validation accuracy ${(lastVal * 100).toFixed(0)}% (best ${(bestVal * 100).toFixed(0)}%). Training alone isn't telling the truth.`,
      'Run 🩺 Check my dataset — class imbalance or a broken folder is the usual culprit.',
    ],
  }
}
