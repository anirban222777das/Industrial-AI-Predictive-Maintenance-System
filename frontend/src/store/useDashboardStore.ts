import { create } from 'zustand';

export interface MachineSummary {
    machine_id: string;
    machine_type: string;
}

export interface FactorySnapshot {
    timestamp_tick: number;
    total_machines: number;
    predicted_failures: number;
    alerts_in_queue: number;
    predicted_failing_machines: string[];
}

type ConnectionStatus = 'CONNECTING' | 'CONNECTED' | 'DISCONNECTED';

interface DashboardState {
    // Connection state
    wsStatus: ConnectionStatus;
    setWsStatus: (status: ConnectionStatus) => void;

    // Factory Overview (Updates via WS every 500ms)
    snapshot: FactorySnapshot | null;
    setSnapshot: (snapshot: FactorySnapshot) => void;

    // Static Machine List (Fetched once)
    machines: MachineSummary[];
    setMachines: (machines: MachineSummary[]) => void;

    // UI State
    selectedMachineId: string | null;
    setSelectedMachineId: (id: string | null) => void;
}

export const useDashboardStore = create<DashboardState>((set) => ({
    wsStatus: 'DISCONNECTED',
    setWsStatus: (status) => set({ wsStatus: status }),

    snapshot: null,
    setSnapshot: (snapshot) => set({ snapshot }),

    machines: [],
    setMachines: (machines) => set({ machines }),

    selectedMachineId: null,
    setSelectedMachineId: (id) => set({ selectedMachineId: id })
}));
