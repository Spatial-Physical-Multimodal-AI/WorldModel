from stages.common import command_line
from stages.stage3.trainer import RecallTrainer


if __name__ == "__main__":
    RecallTrainer(command_line("Wan21/configs/stage3_georecall.yaml")).train()
