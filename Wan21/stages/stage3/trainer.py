from stages.common import StageTrainer
from stages.stage3.dataset import RecallDataset
from stages.stage3.model import RecallDiffusionModel
from wan_utils.checkpoint import load_generator_checkpoint


class RecallTrainer(StageTrainer):
    def build_dataset(self, config):
        if config.pipeline_stage != 3 or config.model_kwargs.get("packed_memory", False):
            raise ValueError("GeoRecall is a separate Stage3, not the old pooling recipe")
        if (config.max_history_frames % 4 or config.image_or_video_shape[1] != 20
                or not 0 <= config.history_sigma_max < 1
                or not 0 <= config.bootstrap_probability < 1
                or not 0 <= config.memory_dropout < 1
                or config.recall_weight <= 0 or config.recall_edge_weight < 0
                or config.memory_lr <= 0 or not 0 <= config.revisit_probability <= 1
                or config.revisit_gap < 4 or config.revisit_gap % 4
                or config.revisit_position_threshold <= 0
                or not 0 < config.revisit_angle_degrees <= 180):
            raise ValueError("invalid GeoRecall training parameters")
        return RecallDataset(config)

    def build_model(self, config, device):
        return RecallDiffusionModel(config, device)

    def initialize_weights(self, generator, path, resuming):
        loaded = load_generator_checkpoint(generator if resuming else generator.backbone, path)
        expected = 3 if resuming else 2
        if loaded.get("config", {}).get("pipeline_stage") != expected:
            raise ValueError(f"Stage3 requires a Stage{expected} checkpoint, not a legacy memory experiment")

    def parameter_groups(self):
        backbone, memory = [], []
        for name, parameter in self.model.generator.module.named_parameters():
            (backbone if name.startswith("backbone.") else memory).append(parameter)
        return [dict(params=backbone, lr_scale=1.0),
                dict(params=memory, lr_scale=self.config.memory_lr / self.config.lr)]
