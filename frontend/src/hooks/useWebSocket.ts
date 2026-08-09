import { useEffect, useRef } from 'react';
import { useDashboardStore } from '../store/useDashboardStore';
import type { FactorySnapshot } from '../store/useDashboardStore';

export function useWebSocket(url: string) {
    const setWsStatus = useDashboardStore(state => state.setWsStatus);
    const setSnapshot = useDashboardStore(state => state.setSnapshot);
    const wsRef = useRef<WebSocket | null>(null);

    useEffect(() => {
        let reconnectTimeout: ReturnType<typeof setTimeout>;
        let isMounted = true;

        const connect = () => {
            if (!isMounted) return;
            
            setWsStatus('CONNECTING');

            const ws = new WebSocket(url);
            wsRef.current = ws;

            ws.onopen = () => {
                if (isMounted) setWsStatus('CONNECTED');
            };

            ws.onmessage = (event) => {
                if (!isMounted) return;
                try {
                    const data = JSON.parse(event.data) as FactorySnapshot;
                    setSnapshot(data);
                } catch (e) {
                    console.error("Failed to parse websocket message", e);
                }
            };

            ws.onclose = () => {
                if (isMounted) {
                    setWsStatus('DISCONNECTED');
                    // Reconnect after 3s
                    reconnectTimeout = setTimeout(connect, 3000);
                }
            };

            ws.onerror = (err) => {
                console.error("WebSocket error", err);
                ws.close();
            };
        };

        connect();

        return () => {
            isMounted = false;
            clearTimeout(reconnectTimeout);
            if (wsRef.current) {
                wsRef.current.close();
            }
        };
    }, [url, setWsStatus, setSnapshot]);
}
