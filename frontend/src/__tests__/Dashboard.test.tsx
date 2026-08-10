import { render, screen, waitFor } from '@testing-library/react';
import { describe, it, expect, beforeEach, vi } from 'vitest';
import App from '../App';
import { useDashboardStore } from '../store/useDashboardStore';
import React from 'react';

// Mock AutoSizer properly
vi.mock('react-virtualized-auto-sizer', () => ({
  __esModule: true,
  AutoSizer: ({ renderProp }: any) => {
    return <div data-testid="autosizer">{renderProp({ height: 800, width: 800 })}</div>;
  }
}));

// Mock react-window
vi.mock('react-window', () => ({
  __esModule: true,
  Grid: ({ cellComponent: Cell, columnCount, rowCount }: any) => {
    return <div data-testid="grid"><Cell columnIndex={0} rowIndex={0} style={{}} /></div>;
  }
}));

// Mock recharts
vi.mock('recharts', () => {
  return {
    ResponsiveContainer: function ResponsiveContainer({ children }: any) { return children; },
    LineChart: function LineChart() { return <div data-testid="line-chart" />; },
    Line: function Line() { return <div />; },
    XAxis: function XAxis() { return <div />; },
    YAxis: function YAxis() { return <div />; },
    CartesianGrid: function CartesianGrid() { return <div />; },
    Tooltip: function Tooltip() { return <div />; },
  }
});

describe('Dashboard Component & Privacy Tests', () => {
    beforeEach(() => {
        // Reset Zustand store
        useDashboardStore.setState({
            wsStatus: 'CONNECTED',
            snapshot: {
                timestamp_tick: 42,
                total_machines: 5000,
                predicted_failures: 2,
                alerts_in_queue: 1,
                predicted_failing_machines: ["MACHINE_0001", "MACHINE_0002"]
            },
            machines: [
                { machine_id: "MACHINE_0001", machine_type: "L" },
                { machine_id: "MACHINE_0002", machine_type: "H" },
                { machine_id: "MACHINE_0003", machine_type: "M" },
            ],
            selectedMachineId: "MACHINE_0001"
        });
        
        // Mock fetch to simulate API responses
        globalThis.fetch = vi.fn().mockImplementation((url: string) => {
            if (url.includes('/machines/MACHINE_0001/history')) {
                return Promise.resolve({
                    ok: true,
                    json: () => Promise.resolve({ history: [] })
                });
            }
            if (url.includes('/machines/MACHINE_0001/explanation')) {
                return Promise.resolve({
                    ok: true,
                    json: () => Promise.resolve({ top_risk_factors: [], protective_factors: [] })
                });
            }
            if (url.includes('/machines/MACHINE_0001')) {
                return Promise.resolve({
                    ok: true,
                    json: () => Promise.resolve({
                        machine_id: "MACHINE_0001",
                        machine_type: "L",
                        prediction: 1,
                        failure_probability: 0.842,
                        "Air temperature [K]": 300.0,
                        "Process temperature [K]": 310.0,
                        "Rotational speed [rpm]": 1500,
                        "Torque [Nm]": 40.0,
                        "Tool wear [min]": 10,
                        // SIMULATE A BACKEND LEAK TO TEST FRONTEND DEFENSE IN DEPTH
                        ground_truth_failure: 1,
                        health_state: "FAILED",
                        TWF: 1
                    })
                });
            }
            if (url.endsWith('/machines')) {
                return Promise.resolve({
                    ok: true,
                    json: () => Promise.resolve({
                        total_machines: 3,
                        machines: [
                            { machine_id: "MACHINE_0001", machine_type: "L" },
                            { machine_id: "MACHINE_0002", machine_type: "H" },
                            { machine_id: "MACHINE_0003", machine_type: "M" }
                        ]
                    })
                });
            }
            if (url.includes('/alerts')) {
                return Promise.resolve({
                    ok: true,
                    json: () => Promise.resolve({ alerts: [
                        { alert_id: "1", machine_id: "MACHINE_0001", event_type: "PREDICTION_TRIGGERED", failure_probability: 0.842 }
                    ]})
                });
            }
            return Promise.resolve({
                ok: true,
                json: () => Promise.resolve({})
            });
        });
    });

    it('renders the model information section correctly', () => {
        render(<App />);
        expect(screen.getByText('XGBoost (Isotonic)')).toBeInTheDocument();
        expect(screen.getByText('0.31')).toBeInTheDocument();
        expect(screen.getByText('AI4I Synthetic')).toBeInTheDocument();
    });

    it('renders the precision alert terminology', async () => {
        render(<App />);
        await waitFor(() => {
            expect(screen.getByText('PREDICTION_TRIGGERED')).toBeInTheDocument();
        });
        expect(screen.getByText(/Prob: 84.2%/)).toBeInTheDocument();
    });

    it('displays PREDICTION TRIGGERED on failing machine detail', async () => {
        render(<App />);
        await waitFor(() => {
            expect(screen.getAllByText('PREDICTION TRIGGERED').length).toBeGreaterThan(0);
        });
        expect(screen.getByText('84.20%')).toBeInTheDocument();
    });

    it('DEFENSE IN DEPTH: ignores unexpected ground truth fields', async () => {
        render(<App />);
        // Wait for detail view to populate
        await waitFor(() => {
            expect(screen.getByText('84.20%')).toBeInTheDocument();
        });
        
        // Assert that the UI does NOT render the leaked ground truth fields
        expect(screen.queryByText('ground_truth_failure')).not.toBeInTheDocument();
        expect(screen.queryByText('health_state')).not.toBeInTheDocument();
        expect(screen.queryByText('FAILED')).not.toBeInTheDocument();
        expect(screen.queryByText('TWF')).not.toBeInTheDocument();
    });

    it('renders the SHAP disclaimer', async () => {
        render(<App />);
        await waitFor(() => {
            expect(screen.getByText(/SHAP explains the underlying XGBoost model's raw decision margins/)).toBeInTheDocument();
        });
    });
});
