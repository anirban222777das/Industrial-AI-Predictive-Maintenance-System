import React, { useMemo } from 'react';
import { useDashboardStore } from '../../store/useDashboardStore';
import { Grid } from 'react-window';
import { AutoSizer } from 'react-virtualized-auto-sizer';
import { useMachineList } from '../../hooks/useApi';

export function MachineGrid() {
    const { loading, error } = useMachineList();
    const machines = useDashboardStore(state => state.machines);
    const snapshot = useDashboardStore(state => state.snapshot);
    const setSelectedMachineId = useDashboardStore(state => state.setSelectedMachineId);
    
    // We get the list of failing machine IDs from the snapshot broadcast
    const failingIds = useMemo(() => new Set(snapshot?.predicted_failing_machines || []), [snapshot?.predicted_failing_machines]);

    if (loading) return <div className="p-8 text-center text-gray-400">Loading factory directory...</div>;
    if (error) return <div className="p-8 text-center text-red-500">Error loading machines: {error}</div>;

    return (
        <div className="flex-1 w-full h-full p-4 overflow-hidden flex flex-col">
            <h2 className="text-lg font-bold mb-4">Machine Explorer ({machines.length} Total)</h2>
            <div className="flex-1 w-full h-full">
                <AutoSizer renderProp={({ height, width }: { height?: number, width?: number }) => {
                    if (height === undefined || width === undefined) return null;
                    const colCount = Math.floor(width / 200) || 1;
                    const rowCount = Math.ceil(machines.length / colCount);
                    const cellWidth = width / colCount;
                    
                    const ResponsiveCell = ({ columnIndex, rowIndex, style }: any) => {
                        const index = rowIndex * colCount + columnIndex;
                        if (index >= machines.length) return null;
                        
                        const machine = machines[index];
                        const isFailing = failingIds.has(machine.machine_id);
                        
                        return (
                            <div style={style} className="p-1">
                                <div 
                                    onClick={() => setSelectedMachineId(machine.machine_id)}
                                    className={`
                                        h-full w-full rounded border cursor-pointer flex flex-col p-2
                                        transition-colors duration-200
                                        ${isFailing 
                                            ? 'bg-industrial-alert/10 border-industrial-alert text-industrial-alert' 
                                            : 'bg-industrial-900 border-industrial-700 hover:border-industrial-accent text-gray-300'
                                        }
                                    `}
                                >
                                    <div className="font-mono text-xs font-bold">{machine.machine_id}</div>
                                    <div className="text-[10px] opacity-75 mt-auto">Type: {machine.machine_type}</div>
                                </div>
                            </div>
                        );
                    };

                    return (
                        <Grid
                            columnCount={colCount}
                            columnWidth={cellWidth}
                            rowCount={rowCount}
                            rowHeight={70}
                            style={{ height, width }}
                            className="custom-scrollbar"
                            cellComponent={ResponsiveCell}
                            cellProps={{}}
                        />
                    );
                }} />
            </div>
        </div>
    );
}
