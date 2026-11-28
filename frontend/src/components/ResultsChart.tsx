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
              <CartesianGrid strokeDasharray="3 3" stroke="#E8E0D0" />
              <XAxis dataKey="epoch" stroke="#9A9284" />
              <YAxis stroke="#9A9284" />
              <Tooltip
                contentStyle={{
                  background: '#FFFFFF',
                  border: '1px solid #E8E0D0',
                  borderRadius: 12,
                  fontSize: 12,
                  boxShadow: '0 4px 12px rgba(43,38,32,0.08)'
                }}
              />
              <Legend />
              <Line type="monotone" dataKey="loss" stroke="#C96F6F" strokeWidth={2} name="Loss" dot={false} />
              <Line type="monotone" dataKey="accuracy" stroke="#2E7D4F" strokeWidth={2} name="Accuracy" dot={false} />
              <Line type="monotone" dataKey="valAccuracy" stroke="#8B7BC7" strokeWidth={2} strokeDasharray="5 4" name="Val Accuracy" dot={false} />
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
