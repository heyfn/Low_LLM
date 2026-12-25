model_persister = None

class ModelPersister:
    def __init__(self):
        pass

    @classmethod
    def get_model_persister(cls):
        global model_persister
        if model_persister is not None:
            return model_persister

        from sys import platform

        if platform == "darwin":
            # Try the MLX persister first (used by the legacy AirLLMLlamaMlx path).
            # If mlx is not installed, fall back to the safetensors persister, which
            # is what the generic AirLLMBaseModel streaming path uses.
            try:
                from .mlx_model_persister import MlxModelPersister
                model_persister = MlxModelPersister()
            except ImportError:
                from .safetensor_model_persister import SafetensorModelPersister
                model_persister = SafetensorModelPersister()
        else:
            from .safetensor_model_persister import SafetensorModelPersister
            model_persister = SafetensorModelPersister()

        return model_persister

    def model_persist_exist(self, layer_name, saving_path):
        pass

    def persist_model(self, state_dict, layer_name, path):
        pass

    def load_model(self, layer_name, path):
        pass