from fastapi import APIRouter, HTTPException
import json
from src.api.state import factory_state

router = APIRouter()

@router.get("/tree/{tree_index}")
async def get_xgboost_tree(tree_index: int):
    # Only return tree if requested index is valid
    try:
        booster = factory_state.runner.base_xgb.get_booster()
        dump = booster.get_dump(dump_format='json')
        num_trees = len(dump)
        if tree_index < 0 or tree_index >= num_trees:
            raise HTTPException(status_code=404, detail="Tree index out of range")
            
        tree_json = json.loads(dump[tree_index])
        
        # We also need to send the feature metadata so the frontend can map 'f0' -> 'Air temperature [K]'
        # and reverse-transform the split_condition values back to raw units for display!
        feature_names = factory_state.runner.feature_names
        
        # Get scaling params for numeric features
        preprocessor = factory_state.runner.preprocessor
        scaler = preprocessor.named_transformers_['num']
        
        scaling_params = {}
        # scaler.mean_ and scaler.scale_ match the first 5 columns in feature_names
        for i, fname in enumerate(feature_names[:5]):
            scaling_params[f"f{i}"] = {
                "mean": float(scaler.mean_[i]),
                "scale": float(scaler.scale_[i])
            }
            
        # For categorical features, they are One-Hot encoded, so raw value is 'L', 'M', 'H'
        # and threshold is 0.5. No scaling params needed, just direct mapping.
        
        feature_map = {f"f{i}": fname for i, fname in enumerate(feature_names)}
        
        return {
            "tree_index": tree_index,
            "total_trees": num_trees,
            "feature_map": feature_map,
            "scaling_params": scaling_params,
            "tree": tree_json
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to extract tree: {str(e)}")
