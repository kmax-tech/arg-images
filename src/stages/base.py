from typing import Tuple, Any

class PipelineStage:
    """
    Base class for all pipeline stages.
    """
    
    def run(
        self, 
        model: Any, 
        data: Any, 
        cfg: Any, 
        artifacts: dict, 
        stage_cfg: Any
    ) -> Tuple[dict, dict, Any]:
        """
        Execute the stage.
        
        Args:
            model: The loaded model (or None).
            data: The dataset object (or list of dicts).
            cfg: The global AppConfig.
            artifacts: Dictionary of artifacts from previous stages.
            stage_cfg: Configuration specific to this stage instance.
            
        Returns:
            (metrics, artifacts, data)
        """
        raise NotImplementedError("Subclasses must implement run()")
