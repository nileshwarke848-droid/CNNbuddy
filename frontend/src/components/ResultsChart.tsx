import { TrainPoint } from '../lib/types'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

interface Props {
  data: TrainPoint[]
  logs: string[]
}

export default function ResultsChart({ data, logs }: Props) {
  return (
    <div className="panel results">
      <h3>📈 Live Results</h3>
      {data.length === 0 ? (
        <p className="hint">Press "Train Model" and watch loss go down & accuracy go up. 📉📈</p>
      ) : (
        <div style={{ height: 220 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="epoch" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="loss" stroke="#ef4444" name="Loss" dot={false} />
              <Line type="monotone" dataKey="accuracy" stroke="#10b981" name="Accuracy" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      <div className="logs">
        {logs.slice(-8).map((l, i) => (
          <div key={i}>{l}</div>
        ))}
      </div>
    </div>
  )
}
