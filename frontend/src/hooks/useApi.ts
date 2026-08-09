import { useState, useEffect } from 'react';
import { useDashboardStore } from '../store/useDashboardStore';

const API_BASE = 'http://127.0.0.1:8000/api';

export function useMachineList() {
    const setMachines = useDashboardStore(state => state.setMachines);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        let isMounted = true;
        fetch(`${API_BASE}/machines`)
            .then(res => res.json())
            .then(data => {
                if (isMounted) {
                    setMachines(data.machines);
                    setLoading(false);
                }
            })
            .catch(err => {
                if (isMounted) {
                    setError(err.message);
                    setLoading(false);
                }
            });
        return () => { isMounted = false; };
    }, [setMachines]);

    return { loading, error };
}

export function useMachineDetail(machineId: string | null) {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        if (!machineId) {
            setData(null);
            return;
        }

        let isMounted = true;
        setLoading(true);
        setError(null);

        // Fetch detail and history concurrently
        Promise.all([
            fetch(`${API_BASE}/machines/${machineId}`).then(res => {
                if (!res.ok) throw new Error("Machine not found");
                return res.json();
            }),
            fetch(`${API_BASE}/machines/${machineId}/history`).then(res => res.json())
        ])
        .then(([detail, historyData]) => {
            if (isMounted) {
                setData({ ...detail, history: historyData.history });
                setLoading(false);
            }
        })
        .catch(err => {
            if (isMounted) {
                setError(err.message);
                setLoading(false);
            }
        });

        return () => { isMounted = false; };
    }, [machineId]);

    // To keep it semi-live, we could poll detail every 1s when selected
    useEffect(() => {
        if (!machineId) return;
        const interval = setInterval(() => {
            fetch(`${API_BASE}/machines/${machineId}`).then(res => {
                if (res.ok) return res.json();
            }).then(detail => {
                setData((prev: any) => prev ? { ...prev, ...detail } : detail);
            }).catch(() => {});
        }, 1000);
        return () => clearInterval(interval);
    }, [machineId]);

    return { data, loading, error };
}

export async function fetchShapExplanation(machineId: string) {
    const res = await fetch(`${API_BASE}/machines/${machineId}/explanation`);
    if (!res.ok) throw new Error("Failed to generate explanation");
    return res.json();
}

export function useAlerts() {
    const [alerts, setAlerts] = useState<any[]>([]);
    const snapshot = useDashboardStore(state => state.snapshot);

    useEffect(() => {
        // Fetch latest alerts when alerts_in_queue changes
        fetch(`${API_BASE}/alerts?limit=50`)
            .then(res => res.json())
            .then(data => {
                setAlerts(data.alerts);
            })
            .catch(() => {});
    }, [snapshot?.alerts_in_queue]);

    return alerts;
}
