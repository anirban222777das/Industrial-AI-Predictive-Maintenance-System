import React from 'react';
import { DashboardLayout } from './components/layout/DashboardLayout';
import { FactoryMetricsCard } from './components/overview/FactoryMetricsCard';
import { AlertCenter } from './components/overview/AlertCenter';
import { MachineGrid } from './components/machines/MachineGrid';
import { MachineDetailView } from './components/detail/MachineDetailView';
import { useWebSocket } from './hooks/useWebSocket';

const WS_URL = 'ws://127.0.0.1:8000/ws/factory';

function App() {
  useWebSocket(WS_URL);

  return (
    <DashboardLayout>
      <div className="flex flex-1 w-full h-full overflow-hidden">
        {/* Left pane: Overview and Grid */}
        <div className="flex-1 flex flex-col min-w-0">
          <FactoryMetricsCard />
          <MachineGrid />
        </div>
        
        {/* Middle pane: Details */}
        <MachineDetailView />

        {/* Right pane: Alerts */}
        <AlertCenter />
      </div>
    </DashboardLayout>
  );
}

export default App;
