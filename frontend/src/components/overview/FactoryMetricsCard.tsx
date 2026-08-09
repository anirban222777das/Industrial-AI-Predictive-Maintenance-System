import React from 'react';
import { useDashboardStore } from '../../store/useDashboardStore';

export function FactoryMetricsCard() {
    const snapshot = useDashboardStore(state => state.snapshot);
    
    if (!snapshot) {
        return <div className="p-4 text-gray-400">Waiting for telemetry...</div>;
    }

    return (
        <div className="grid grid-cols-4 gap-4 p-4 border-b border-industrial-700 bg-industrial-800">
            <div className="bg-industrial-900 p-4 rounded border border-industrial-700">
                <div className="text-sm text-gray-400 mb-1">Active Machines</div>
                <div className="text-2xl font-mono">{snapshot.total_machines.toLocaleString()}</div>
            </div>
            <div className="bg-industrial-900 p-4 rounded border border-industrial-700">
                <div className="text-sm text-gray-400 mb-1">Currently Predicted Failures (P ≥ 0.31)</div>
                <div className="text-2xl font-mono text-industrial-alert">
                    {snapshot.predicted_failures}
                </div>
            </div>
            <div className="bg-industrial-900 p-4 rounded border border-industrial-700">
                <div className="text-sm text-gray-400 mb-1">Failing Ratio</div>
                <div className="text-2xl font-mono">{((snapshot.predicted_failures / snapshot.total_machines) * 100).toFixed(2)}%</div>
            </div>
            <div className="bg-industrial-900 p-4 rounded border border-industrial-700">
                <div className="text-sm text-gray-400 mb-1">Cumulative Historical Alerts</div>
                <div className="text-2xl font-mono">{snapshot.alerts_in_queue}</div>
            </div>
        </div>
    );
}
