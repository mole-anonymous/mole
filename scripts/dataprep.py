import hydra
from omegaconf import DictConfig
from pathlib import Path

config_path = str(Path(__file__).resolve().parents[1] / "configs")


@hydra.main(version_base="1.3.2", config_path=config_path, config_name="default")
def main(config: DictConfig):
    dataprep = hydra.utils.instantiate(config.dataset.dataprep)
    dataprep.run()


if __name__ == "__main__":
    main()
