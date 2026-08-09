import React, { useState } from 'react';
import { fetchShapExplanation } from '../../hooks/useApi';
import { AlertCircle, TrendingUp, TrendingDown } from 'lucide-react';

export function ShapPanel({ machineId }: { machineId: string }) {
    const [explanation, setExplanation] = useState<any>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const handleGenerate = async () => {
        setLoading(true);
        setError(null);
        try {
            const data = await fetchShapExplanation(machineId);
            setExplanation(data);
        } catch (err: any) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="bg-industrial-800 p-4 rounded border border-industrial-700">
            <div className="flex justify-between items-center mb-4">
                <h3 className="text-sm text-gray-400 tracking-wider">SHAP EXPLAINABILITY (ON-DEMAND)</h3>
                <button 
                    onClick={handleGenerate}
                    disabled={loading}
                    className="px-3 py-1 bg-industrial-accent text-industrial-900 rounded text-sm font-bold hover:bg-cyan-400 disabled:opacity-50 transition-colors"
                >
                    {loading ? 'Generating...' : 'Generate SHAP'}
                </button>
            </div>

            <div className="bg-industrial-900 p-3 rounded border border-industrial-700 mb-4 flex items-start space-x-3 text-xs text-gray-400">
                <AlertCircle size={16} className="text-industrial-accent shrink-0 mt-0.5" />
                <p>
                    <strong>Technical Note:</strong> SHAP explains the underlying XGBoost model's raw decision margins prior to isotonic calibration. Impact values do not equate directly to percentage points of final probability, but they correctly rank which sensors drove the model's logic.
                </p>
            </div>

            {error && <div className="text-red-500 text-sm mb-4">{error}</div>}

            {explanation && (
                <div className="grid grid-cols-2 gap-4">
                    <div>
                        <h4 className="text-xs font-bold text-industrial-alert mb-2 flex items-center">
                            <TrendingUp size={14} className="mr-1" /> TOP RISK FACTORS
                        </h4>
                        <div className="space-y-2">
                            {explanation.top_risk_factors.map((factor: any, i: number) => (
                                <div key={i} className="flex justify-between items-center bg-industrial-900 p-2 rounded border border-industrial-700/50">
                                    <span className="text-xs font-mono">{factor.feature}</span>
                                    <span className="text-xs font-mono text-industrial-alert">+{factor.impact.toFixed(3)}</span>
                                </div>
                            ))}
                            {explanation.top_risk_factors.length === 0 && (
                                <div className="text-xs text-gray-500">None</div>
                            )}
                        </div>
                    </div>
                    
                    <div>
                        <h4 className="text-xs font-bold text-green-500 mb-2 flex items-center">
                            <TrendingDown size={14} className="mr-1" /> PROTECTIVE FACTORS
                        </h4>
                        <div className="space-y-2">
                            {explanation.protective_factors.map((factor: any, i: number) => (
                                <div key={i} className="flex justify-between items-center bg-industrial-900 p-2 rounded border border-industrial-700/50">
                                    <span className="text-xs font-mono">{factor.feature}</span>
                                    <span className="text-xs font-mono text-green-500">{factor.impact.toFixed(3)}</span>
                                </div>
                            ))}
                            {explanation.protective_factors.length === 0 && (
                                <div className="text-xs text-gray-500">None</div>
                            )}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
