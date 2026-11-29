// Prints simulateShapes() output for a cases JSON file — used by scripts/check_simulators.py
// to prove the TS and Python shape simulators stay in lock-step.
import * as fs from 'fs'
import { simulateShapes } from '../src/lib/simulate'

const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'))
const out = payload.cases.map((c: any) => simulateShapes(c.layers, { inChannels: c.meta.in_channels, inputSize: c.meta.input_size, numClasses: 10, shape: [c.meta.input_size, c.meta.input_size, c.meta.in_channels] }))
process.stdout.write(JSON.stringify(out))
