import { TrainPoint } from '../lib/types'
import { trainingVerdict } from '../lib/verdict'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

interface Props {
  data: TrainPoint[]
  logs: string[]
  /** 'mae' for runs that estimate a number instead of picking a category. */
  metric?: 'accuracy' | 'mae'
}

export default function ResultsChart({ data, logs, metric = 'accuracy' }: Props) {
  const verdict = trainingVerdict(data)
  const estimating = metric === 'mae' || data[data.length - 1]?.metric === 'mae'
  return (
    <div className="panel results">
      <h3>📈 Live Results</h3>
      {data.length === 0 ? (
        <div className="chart-empty">
          <div className="chart-empty-icon">📉📈</div>
          <p><strong>No runs yet.</strong><br />Press Train Model and watch the loss fall and accuracy climb.</p>
        </div>
      ) : (
        <div style={{ height: 220 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#ECE6D9" vertical={false} />
              <XAxis dataKey="epoch" stroke="#8F887C" tickLine={false} axisLine={false} />
              <YAxis stroke="#8F887C" tickLine={false} axisLine={false} width={34} />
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
              <Line type="monotone" dataKey="loss" stroke="#C4632E" strokeWidth={2} name={estimating ? 'Training loss' : 'Loss'} dot={false} />
              {estimating ? (
                <>
                  <Line type="monotone" dataKey="error" stroke="#2E7D4F" strokeWidth={2} name="Avg error (training rows)" dot={false} />
                  <Line type="monotone" dataKey="valLoss" stroke="#6F5FD0" strokeWidth={2} strokeDasharray="5 4" name="Avg error (held-back rows)" dot={false} />
                </>
              ) : (
                <>
                  <Line type="monotone" dataKey="accuracy" stroke="#2E7D4F" strokeWidth={2} name="Accuracy" dot={false} />
                  <Line type="monotone" dataKey="valAccuracy" stroke="#6F5FD0" strokeWidth={2} strokeDasharray="5 4" name="Val Accuracy" dot={false} />
                </>
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      {verdict && (
        <div className={`verdict verdict-${verdict.level}`} role="status">
          <strong>{verdict.title}</strong>
          <ul>{verdict.lines.map((l) => <li key={l}>{l}</li>)}</ul>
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
