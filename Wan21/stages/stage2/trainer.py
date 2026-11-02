from stages.common import StageTrainer
from stages.stage2.dataset import ShortCausalDataset
from stages.stage2.model import ShortCausalModel


class ShortCausalTrainer(StageTrainer):
    def build_dataset(self, config):
        if config.pipeline_stage != 2 or config.model_kwargs.get("packed_memory", False):
            raise ValueError("short Stage2 cannot enable packed history or long-memory training")
        if not 0 <= config.origin_probability <= 1:
            raise ValueError("origin_probability must be in [0,1]")
        return ShortCausalDataset(config)

    def build_model(self, config, device):
        return ShortCausalModel(config, device)
