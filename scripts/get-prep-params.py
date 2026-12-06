"""
get parameters required for data preprocessing and save them to a file.
"""

from omegaconf import OmegaConf


data_config = OmegaConf.load("../configs/dataset/phase2-mc.yaml")
dataset_config = OmegaConf.load("../configs/data_load/default.yaml")

print(f"{data_config=}")
print(f"{dataset_config=}")
