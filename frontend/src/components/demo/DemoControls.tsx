import React, { useState, useEffect } from 'react';
import { Play, Square, AlertTriangle } from 'lucide-react';

interface DemoControlsProps {
    machineId: string;
}

export function DemoControls({ machineId }: DemoControlsProps) {
    const [demoEnabled, setDemoEnabled] = useState(false);
    const [demoActive, setDemoActive] = useState(false);
    const [errorMsg, setErrorMsg] = useState('');

    // Check if demo mode is enabled on mount
    useEffect(() => {
        const checkStatus = async () => {
            try {
                const res = await fetch('http://localhost:8000/api/demo/status');
                if (res.ok) {
                    const data = await res.json();
                    setDemoEnabled(data.demo_enabled);
                    setDemoActive(data.demo_active);
                }
            } catch {
                // Backend might not support this yet
            }
        };
        checkStatus();
        const interval = setInterval(checkStatus, 2000);
        return () => clearInterval(interval);
    }, []);

    // If demo mode is not enabled, don't render anything
    if (!demoEnabled) return null;

    const startDemo = async () => {
        setErrorMsg('');
        try {
            const res = await fetch(`http://localhost:8000/api/demo/start/${machineId}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ duration_seconds: 30 })
            });
            if (!res.ok) {
                const data = await res.json();
                throw new Error(data.detail || 'Failed to start demo');
            }
            setDemoActive(true);
        } catch (e: any) {
            setErrorMsg(e.message);
        }
    };

    const stopDemo = async () => {
        try {
            await fetch('http://localhost:8000/api/demo/stop', { method: 'POST' });
            setDemoActive(false);
        } catch (e: any) {
            console.error('Failed to stop demo', e);
        }
    };

    return (
        <div className="bg-industrial-800 p-4 rounded border border-industrial-alert/50 relative overflow-hidden">
            <div className="absolute top-0 left-0 w-1 h-full bg-industrial-alert"></div>
            
            <div className="flex justify-between items-start mb-2">
                <div>
                    <h3 className="text-industrial-alert font-bold flex items-center gap-2">
                        <AlertTriangle size={14} />
                        CONTROLLED DEMONSTRATION
                    </h3>
                    <p className="text-xs text-gray-400 mt-1">Synthetic scenario — not real industrial telemetry</p>
                </div>
                
                {!demoActive ? (
                    <button 
                        onClick={startDemo}
                        className="flex items-center gap-2 px-3 py-1.5 bg-industrial-700 hover:bg-industrial-600 border border-industrial-600 rounded text-sm transition-colors"
                    >
                        <Play size={14} className="text-green-400" />
                        Start Degradation
                    </button>
                ) : (
                    <button 
                        onClick={stopDemo}
                        className="flex items-center gap-2 px-3 py-1.5 bg-red-900/30 hover:bg-red-900/50 border border-red-800 rounded text-sm transition-colors text-red-400"
                    >
                        <Square size={14} />
                        Stop Demo
                    </button>
                )}
            </div>

            <p className="text-[10px] text-gray-500 mt-1">
                Overrides observable sensor values on this machine to produce a controlled stress scenario. 
                The real locked ML pipeline (predict_proba → isotonic calibration → 0.31 threshold) calculates the prediction normally.
            </p>

            {demoActive && (
                <div className="text-xs text-industrial-accent animate-pulse mt-2">
                    ● Override active — injecting accelerated tool wear and torque degradation (30s duration)
                </div>
            )}
            
            {errorMsg && (
                <div className="text-xs text-red-400 mt-2">
                    Error: {errorMsg}
                </div>
            )}
        </div>
    );
}
