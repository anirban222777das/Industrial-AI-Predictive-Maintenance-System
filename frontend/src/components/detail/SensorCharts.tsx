import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

export function SensorCharts({ history }: { history: any[] }) {
    if (!history || history.length === 0) return null;

    // Formatting for Recharts
    const chartData = [...history].map(pt => ({
        tick: pt.timestamp_tick,
        torque: pt["Torque [Nm]"],
        speed: pt["Rotational speed [rpm]"],
        prob: pt.failure_probability * 100
    }));

    return (
        <div className="bg-industrial-800 p-4 rounded border border-industrial-700">
            <h3 className="text-sm text-gray-400 mb-4 tracking-wider">TELEMETRY HISTORY (LAST {history.length} TICKS)</h3>
            
            <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                        <XAxis dataKey="tick" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                        <YAxis yAxisId="left" stroke="#06b6d4" tick={{ fontSize: 12 }} domain={['auto', 'auto']} />
                        <YAxis yAxisId="right" orientation="right" stroke="#f59e0b" tick={{ fontSize: 12 }} domain={[0, 100]} />
                        <Tooltip 
                            contentStyle={{ backgroundColor: '#1e293b', borderColor: '#334155' }}
                            itemStyle={{ color: '#e2e8f0' }}
                        />
                        <Line yAxisId="left" type="monotone" dataKey="torque" name="Torque (Nm)" stroke="#06b6d4" dot={false} strokeWidth={2} />
                        <Line yAxisId="left" type="monotone" dataKey="speed" name="Speed (rpm)" stroke="#818cf8" dot={false} strokeWidth={2} />
                        <Line yAxisId="right" type="stepAfter" dataKey="prob" name="Failure Prob (%)" stroke="#f59e0b" dot={false} strokeWidth={2} />
                    </LineChart>
                </ResponsiveContainer>
            </div>
        </div>
    );
}
