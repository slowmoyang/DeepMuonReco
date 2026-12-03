"""
get parameters required for data preprocessing and save them to a file.
"""

from omegaconf import OmegaConf


data_config = OmegaConf.load("../configs/data/mu2030pu.yaml")
dataset_config = OmegaConf.load("../configs/dataset/default.yaml")

print(f"{data_config=}")
print(f"{dataset_config=}")
