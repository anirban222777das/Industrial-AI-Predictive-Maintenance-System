import React from 'react';
import { useDashboardStore } from '../../store/useDashboardStore';
import { Activity, Server, AlertTriangle, ShieldCheck } from 'lucide-react';

export function DashboardLayout({ children }: { children: React.ReactNode }) {
    const wsStatus = useDashboardStore(state => state.wsStatus);

    return (
        <div className="min-h-screen bg-industrial-900 text-industrial-text flex flex-col">
            <header className="border-b border-industrial-700 bg-industrial-800 p-4 flex justify-between items-center shrink-0">
                <div className="flex items-center space-x-3">
                    <Activity className="text-industrial-accent" />
                    <h1 className="text-xl font-bold tracking-wider">FACTORY CONTROL CENTER <span className="text-sm font-normal text-gray-500 ml-2">(Synthetic Digital Twin)</span></h1>
                </div>
                <div className="flex items-center space-x-6 text-sm">
                    <div className="flex items-center space-x-2">
                        <span className="text-gray-400">Model:</span>
                        <span className="font-mono bg-industrial-700 px-2 py-1 rounded text-xs">XGBoost (Isotonic)</span>
                    </div>
                    <div className="flex items-center space-x-2">
                        <span className="text-gray-400">Threshold:</span>
                        <span className="font-mono bg-industrial-700 px-2 py-1 rounded text-xs">0.31</span>
                    </div>
                    <div className="flex items-center space-x-2">
                        <span className="text-gray-400">Data Source:</span>
                        <span className="font-mono text-gray-300 text-xs">AI4I Synthetic</span>
                    </div>
                    <div className="flex items-center space-x-2 border-l border-industrial-700 pl-6">
                        {wsStatus === 'CONNECTED' && (
                            <div className="flex items-center space-x-2 text-green-400">
                                <Server size={16} />
                                <span>Connected</span>
                            </div>
                        )}
                        {wsStatus === 'CONNECTING' && (
                            <div className="flex items-center space-x-2 text-yellow-500 animate-pulse">
                                <Server size={16} />
                                <span>Connecting...</span>
                            </div>
                        )}
                        {wsStatus === 'DISCONNECTED' && (
                            <div className="flex items-center space-x-2 text-industrial-danger animate-pulse">
                                <AlertTriangle size={16} />
                                <span>Disconnected</span>
                            </div>
                        )}
                    </div>
                </div>
            </header>
            
            <main className="flex-1 overflow-hidden flex">
                {children}
            </main>
        </div>
    );
}
