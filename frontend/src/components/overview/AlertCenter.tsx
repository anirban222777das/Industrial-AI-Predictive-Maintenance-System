import React from 'react';
import { useAlerts } from '../../hooks/useApi';
import { useDashboardStore } from '../../store/useDashboardStore';
import { AlertCircle, CheckCircle } from 'lucide-react';

export function AlertCenter() {
    const alerts = useAlerts();
    const setSelectedMachineId = useDashboardStore(state => state.setSelectedMachineId);

    return (
        <div className="flex flex-col h-full bg-industrial-800 border-l border-industrial-700 w-80 shrink-0">
            <div className="p-4 border-b border-industrial-700 bg-industrial-900 sticky top-0">
                <h2 className="font-bold tracking-widest text-sm text-gray-300">PREDICTION ALERTS</h2>
            </div>
            
            <div className="flex-1 overflow-y-auto p-2 space-y-2">
                {alerts.length === 0 ? (
                    <div className="text-gray-500 text-sm text-center p-4">No recent prediction alerts.</div>
                ) : (
                    alerts.map((alert: any) => (
                        <div 
                            key={alert.alert_id}
                            onClick={() => setSelectedMachineId(alert.machine_id)}
                            className="bg-industrial-900 p-3 rounded border border-industrial-700 hover:border-industrial-accent cursor-pointer transition-colors"
                        >
                            <div className="flex items-center space-x-2 mb-2">
                                {alert.event_type === 'PREDICTION_TRIGGERED' ? (
                                    <AlertCircle size={16} className="text-industrial-alert" />
                                ) : (
                                    <CheckCircle size={16} className="text-green-500" />
                                )}
                                <span className="font-mono text-xs">{alert.machine_id}</span>
                            </div>
                            <div className="text-xs text-gray-400">
                                {alert.event_type}
                            </div>
                            <div className="text-sm font-mono mt-2">
                                Prob: {(alert.failure_probability * 100).toFixed(1)}%
                            </div>
                        </div>
                    ))
                )}
            </div>
        </div>
    );
}
