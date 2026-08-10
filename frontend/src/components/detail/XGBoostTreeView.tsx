import React, { useState, useEffect, useMemo } from 'react';
import { Network } from 'lucide-react';

interface TreeData {
    tree_index: number;
    total_trees: number;
    feature_map: Record<string, string>;
    scaling_params: Record<string, { mean: number; scale: number }>;
    tree: any;
}

interface XGBoostTreeViewProps {
    machineData: any;
}

export function XGBoostTreeView({ machineData }: XGBoostTreeViewProps) {
    const [treeIndex, setTreeIndex] = useState(0);
    const [treeData, setTreeData] = useState<TreeData | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');

    useEffect(() => {
        let mounted = true;
        const fetchTree = async () => {
            setLoading(true);
            try {
                const res = await fetch(`http://localhost:8000/api/explain/tree/${treeIndex}`);
                if (!res.ok) throw new Error('Failed to fetch tree');
                const data = await res.json();
                if (mounted) {
                    setTreeData(data);
                    setError('');
                }
            } catch (err: any) {
                if (mounted) setError(err.message);
            } finally {
                if (mounted) setLoading(false);
            }
        };
        fetchTree();
        return () => { mounted = false; };
    }, [treeIndex]);

    // Compute the active path based on current machineData
    const activePath = useMemo(() => {
        if (!treeData || !machineData) return new Set<number>();
        const path = new Set<number>();
        
        let currentNode = treeData.tree;
        while (currentNode) {
            path.add(currentNode.nodeid);
            if (currentNode.leaf !== undefined) break;

            const splitFeat = currentNode.split; // e.g. "f0"
            const featName = treeData.feature_map[splitFeat];
            
            let rawVal = 0;
            if (featName.startsWith("Type_")) {
                const typeSuffix = featName.split("_")[1];
                rawVal = machineData.machine_type === typeSuffix ? 1 : 0;
            } else {
                rawVal = machineData[featName] || 0;
            }

            const scaleParams = treeData.scaling_params[splitFeat];
            let satisfiesCondition = false;
            
            if (scaleParams) {
                // Numeric feature: compare scaled value
                const scaledVal = (rawVal - scaleParams.mean) / scaleParams.scale;
                satisfiesCondition = scaledVal < currentNode.split_condition;
            } else {
                // Categorical feature: direct comparison (usually < 0.5)
                satisfiesCondition = rawVal < currentNode.split_condition;
            }

            // Find next node in children
            const nextId = satisfiesCondition ? currentNode.yes : currentNode.no;
            const nextNode = currentNode.children?.find((c: any) => c.nodeid === nextId);
            if (!nextNode) break; // Shouldn't happen
            currentNode = nextNode;
        }
        
        return path;
    }, [treeData, machineData]);

    if (error) return <div className="p-4 text-red-400 bg-industrial-800 rounded">Error loading tree: {error}</div>;
    if (!treeData && loading) return <div className="p-4 text-gray-400 bg-industrial-800 rounded">Loading Tree...</div>;
    if (!treeData) return null;

    return (
        <div className="bg-industrial-800 rounded border border-industrial-700 overflow-hidden flex flex-col">
            <div className="p-3 border-b border-industrial-700 bg-industrial-800/80 flex justify-between items-center">
                <div className="flex items-center gap-2 text-gray-200">
                    <Network size={16} className="text-industrial-accent" />
                    <h3 className="font-bold">XGBoost Ensemble — Decision Tree View</h3>
                </div>
                <div className="flex items-center gap-2">
                    <span className="text-xs text-gray-400">Tree Index:</span>
                    <select 
                        value={treeIndex}
                        onChange={(e) => setTreeIndex(Number(e.target.value))}
                        className="bg-industrial-900 border border-industrial-700 rounded text-xs p-1"
                    >
                        {Array.from({ length: treeData.total_trees }).map((_, i) => (
                            <option key={i} value={i}>Tree {i}</option>
                        ))}
                    </select>
                </div>
            </div>
            
            <div className="p-3 bg-industrial-900/50 text-xs text-gray-400 border-b border-industrial-700 leading-relaxed">
                <p>XGBoost is an ensemble of decision trees. This view shows one tree from the ensemble and its deterministic decision path for the selected machine. <strong>This visualization shows the decision path through one tree in the XGBoost ensemble.</strong></p>
            </div>

            <div className="p-4 overflow-x-auto flex justify-center bg-industrial-900 min-h-[300px]">
                <TreeNode 
                    node={treeData.tree} 
                    treeData={treeData} 
                    activePath={activePath} 
                    machineData={machineData} 
                />
            </div>
        </div>
    );
}

// Recursive Tree Node Component
function TreeNode({ node, treeData, activePath, machineData }: { node: any, treeData: TreeData, activePath: Set<number>, machineData: any }) {
    if (!node) return null;
    const isActive = activePath.has(node.nodeid);
    
    if (node.leaf !== undefined) {
        return (
            <div className={`flex flex-col items-center mx-2 my-1 transition-all duration-500`}>
                <div className={`px-3 py-1.5 rounded text-xs border ${isActive ? 'bg-industrial-accent/20 border-industrial-accent text-industrial-accent font-bold ring-2 ring-industrial-accent/50 shadow-[0_0_15px_rgba(45,212,191,0.4)]' : 'bg-industrial-800 border-industrial-700 text-gray-500'}`}>
                    Leaf: {node.leaf.toFixed(4)}
                </div>
            </div>
        );
    }

    const splitFeat = node.split;
    const featName = treeData.feature_map[splitFeat];
    const scaleParams = treeData.scaling_params[splitFeat];
    
    let rawThreshold = node.split_condition;
    let displayFeatName = featName;
    let actualVal = 0;

    if (scaleParams) {
        // Unscale threshold for display
        rawThreshold = (node.split_condition * scaleParams.scale) + scaleParams.mean;
        actualVal = machineData[featName] || 0;
    } else if (featName.startsWith("Type_")) {
        const typeSuffix = featName.split("_")[1];
        actualVal = machineData.machine_type === typeSuffix ? 1 : 0;
        displayFeatName = `Is Type ${typeSuffix}?`;
    }

    const isYesBranchActive = isActive && node.children?.find((c:any) => c.nodeid === node.yes) && activePath.has(node.yes);
    const isNoBranchActive = isActive && node.children?.find((c:any) => c.nodeid === node.no) && activePath.has(node.no);

    return (
        <div className="flex flex-col items-center mx-2">
            <div className={`p-2 rounded text-xs border flex flex-col items-center gap-1 transition-all duration-500 min-w-[120px] ${isActive ? 'bg-industrial-700 border-industrial-accent/50 shadow-[0_0_10px_rgba(45,212,191,0.2)]' : 'bg-industrial-800 border-industrial-700 text-gray-400'}`}>
                <span className={`font-bold ${isActive ? 'text-gray-100' : ''}`}>{displayFeatName}</span>
                <span className={isActive ? 'text-gray-300' : 'text-gray-500'}>&lt; {rawThreshold.toFixed(2)}</span>
                {isActive && (
                    <div className="mt-1 pt-1 border-t border-industrial-600 w-full text-center text-[10px]">
                        Actual: {actualVal.toFixed(2)}
                    </div>
                )}
            </div>

            <div className="flex justify-center mt-4 relative w-full">
                {/* Lines */}
                <div className="absolute w-1/2 h-4 border-t border-l border-industrial-600 top-0 right-1/2 rounded-tl"></div>
                <div className="absolute w-1/2 h-4 border-t border-r border-industrial-600 top-0 left-1/2 rounded-tr"></div>
                
                {node.children && (
                    <div className="flex gap-4 pt-4 relative w-full justify-center">
                        {node.children.map((child: any) => {
                            const isChildYes = child.nodeid === node.yes;
                            const isBranchActive = isChildYes ? isYesBranchActive : isNoBranchActive;
                            
                            return (
                                <div key={child.nodeid} className="flex flex-col items-center">
                                    <span className={`text-[10px] absolute -top-1 ${isChildYes ? 'right-[55%]' : 'left-[55%]'} px-1 rounded ${isBranchActive ? 'bg-industrial-accent text-industrial-900 font-bold' : 'text-gray-500 bg-industrial-900'}`}>
                                        {isChildYes ? 'YES' : 'NO'}
                                    </span>
                                    <TreeNode 
                                        node={child} 
                                        treeData={treeData} 
                                        activePath={activePath} 
                                        machineData={machineData} 
                                    />
                                </div>
                            );
                        })}
                    </div>
                )}
            </div>
        </div>
    );
}
