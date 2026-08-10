import React from 'react';
import { useMachineDetail } from '../../hooks/useApi';
import { useDashboardStore } from '../../store/useDashboardStore';
import { X, Cpu, Thermometer, Disc, Gauge, Activity } from 'lucide-react';
import { SensorCharts } from './SensorCharts';
import { ShapPanel } from './ShapPanel';
import { DemoControls } from '../demo/DemoControls';
import { XGBoostTreeView } from './XGBoostTreeView';

export function MachineDetailView() {
    const selectedMachineId = useDashboardStore(state => state.selectedMachineId);
    const setSelectedMachineId = useDashboardStore(state => state.setSelectedMachineId);
    
    const { data, loading, error } = useMachineDetail(selectedMachineId);

    if (!selectedMachineId) {
        return (
            <div className="flex-1 flex items-center justify-center text-gray-500 bg-industrial-900 border-l border-industrial-700">
                Select a machine from the grid to view details
            </div>
        );
    }

    if (loading && !data) {
        return <div className="flex-1 p-8 text-gray-400 bg-industrial-900 border-l border-industrial-700">Loading {selectedMachineId}...</div>;
    }

    if (error) {
        return (
            <div className="flex-1 p-8 bg-industrial-900 border-l border-industrial-700">
                <div className="text-red-500 mb-4">Error loading {selectedMachineId}: {error}</div>
                <button onClick={() => setSelectedMachineId(null)} className="px-4 py-2 bg-industrial-800 rounded">Close</button>
            </div>
        );
    }

    if (!data) return null;

    const isFailing = data.prediction === 1;

    return (
        <div className="flex-1 flex flex-col bg-industrial-900 border-l border-industrial-700 overflow-y-auto custom-scrollbar">
            {/* Header */}
            <div className="flex justify-between items-center p-4 border-b border-industrial-700 bg-industrial-800 sticky top-0 z-10">
                <div className="flex items-center space-x-4">
                    <h2 className="text-xl font-bold font-mono">{data.machine_id}</h2>
                    <span className="px-2 py-1 bg-industrial-700 rounded text-xs">Type: {data.machine_type}</span>
                    {isFailing ? (
                        <span className="px-2 py-1 bg-industrial-alert/20 text-industrial-alert border border-industrial-alert rounded text-xs animate-pulse">
                            PREDICTION TRIGGERED
                        </span>
                    ) : (
                        <span className="px-2 py-1 bg-green-900/50 text-green-400 border border-green-800 rounded text-xs">
                            NORMAL
                        </span>
                    )}
                </div>
                <button onClick={() => setSelectedMachineId(null)} className="p-2 hover:bg-industrial-700 rounded transition-colors">
                    <X size={20} />
                </button>
            </div>

            <div className="p-4 space-y-6">
                {/* Demo Controls */}
                <DemoControls machineId={data.machine_id} />

                {/* Probability Card */}
                <div className="bg-industrial-800 p-4 rounded border border-industrial-700 flex justify-between items-center">
                    <div>
                        <h3 className="text-sm text-gray-400 mb-1">Calibrated Failure Probability</h3>
                        <div className="text-xs text-gray-500">Classification Threshold: 0.31</div>
                    </div>
                    <div className={`text-4xl font-mono ${isFailing ? 'text-industrial-alert' : 'text-industrial-accent'}`}>
                        {(data.failure_probability * 100).toFixed(2)}%
                    </div>
                </div>

                {/* Sensor Grid */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    <SensorCard title="Air Temp" val={data["Air temperature [K]"]} unit="K" icon={<Thermometer size={16}/>} />
                    <SensorCard title="Process Temp" val={data["Process temperature [K]"]} unit="K" icon={<Thermometer size={16}/>} />
                    <SensorCard title="Rotational Speed" val={data["Rotational speed [rpm]"]} unit="rpm" icon={<Disc size={16}/>} />
                    <SensorCard title="Torque" val={data["Torque [Nm]"]} unit="Nm" icon={<Gauge size={16}/>} />
                    <SensorCard title="Tool Wear" val={data["Tool wear [min]"]} unit="min" icon={<Activity size={16}/>} />
                </div>

                {/* XGBoost Tree View */}
                <XGBoostTreeView machineData={data} />

                {/* SHAP Explanation */}
                <div>
                    <div className="text-xs text-gray-400 mb-2 px-1">
                        <strong>SHAP:</strong> Feature contribution across the entire model ensemble.
                    </div>
                    <ShapPanel machineId={data.machine_id} />
                </div>

                {/* History Charts */}
                {data.history && data.history.length > 0 && (
                    <SensorCharts history={data.history} />
                )}
            </div>
        </div>
    );
}

function SensorCard({ title, val, unit, icon }: { title: string, val: number, unit: string, icon: React.ReactNode }) {
    return (
        <div className="bg-industrial-800 p-3 rounded border border-industrial-700 flex flex-col">
            <div className="flex items-center space-x-2 text-gray-400 text-xs mb-2">
                {icon}
                <span>{title}</span>
            </div>
            <div className="text-lg font-mono">
                {val.toFixed(2)} <span className="text-xs text-gray-500">{unit}</span>
            </div>
        </div>
    );
}
