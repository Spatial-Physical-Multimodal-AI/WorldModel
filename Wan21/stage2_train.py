from stages.common import command_line
from stages.stage2.trainer import ShortCausalTrainer


if __name__ == "__main__":
    ShortCausalTrainer(command_line("Wan21/configs/stage2_short_causal.yaml")).train()
