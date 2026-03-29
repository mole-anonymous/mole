import argparse
import os

from omegaconf import DictConfig, OmegaConf
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

current_file_path = os.path.abspath(__file__)
package_dir = os.path.dirname(os.path.dirname(current_file_path))


def parser_helper():
    # set up parser:
    parser = argparse.ArgumentParser(description="Test dataset preparation")
    parser.add_argument(
        "--config_path",
        type=str,
        default=os.path.join(package_dir, "configs/default.yaml"),
        help="Path to the config file",
    )
    parser.add_argument(
        "--input-xyz",
        type=str,
        required=True,
        help="Input XYZ path for trajectory (.xyz file) or a directory of .xyz files",
    )
    args = parser.parse_args()
    return args


def prep_data(dataprep_config: DictConfig, dataset_path: str, xyz_path: str) -> None:
    dataprep_cfg = OmegaConf.merge(
        dataprep_config,
        {"dataset_path": dataset_path, "xyz_path": xyz_path},
    )
    dataprep = instantiate(dataprep_cfg)
    dataprep.run()


def main():
    args = parser_helper()

    # get dataset path prefix from config
    config_path = args.config_path
    config_dir = os.path.dirname(config_path)
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    with initialize_config_dir(version_base="1.3.2", config_dir=config_dir):
        config = compose(config_name=config_name)
    try:
        dataset_path_prefix = config.profile.dataset_path_prefix
        dataprep_config = config.dataset.dataprep
    except Exception as e:
        raise ValueError(
            "Invalid config: expected `profile.dataset_path_prefix` and `dataset.dataprep` to exist. "
            f"Original error: {e}"
        )

    input_xyz = args.input_xyz

    # Gather input .xyz files
    if os.path.isdir(input_xyz):
        xyz_files = sorted(
            os.path.join(input_xyz, fname)
            for fname in os.listdir(input_xyz)
            if fname.endswith(".xyz")
        )
        if not xyz_files:
            raise ValueError(f"No .xyz files found in directory: {input_xyz}")
    else:
        xyz_files = [input_xyz]

    for xyz_path in xyz_files:
        if not os.path.isfile(xyz_path):
            print(f"Warning: {xyz_path} is not a file, skipping.")
            continue

        test_name, ext = os.path.splitext(os.path.basename(xyz_path))
        if ext != ".xyz":
            print(f"Warning: {xyz_path} does not have .xyz extension, skipping.")
            continue

        out_dir = os.path.join(dataset_path_prefix, "test_dataset", test_name)
        os.makedirs(out_dir, exist_ok=True)
        prep_data(
            dataprep_config=dataprep_config, dataset_path=out_dir, xyz_path=xyz_path
        )


if __name__ == "__main__":
    main()
