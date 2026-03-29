import os
import argparse
import time
import json

from egsmole.utils.eval_utils import (
    # cc_settings_default,
    cc_settings_chemical_accuracy,
    cc_settings_intermediate,
    build_inv_folder_table,
    cc_cycle_reduction_default,
    cc_timing,
)


def parser_helper():
    # set up parser:
    parser = argparse.ArgumentParser(description="Time CCSD calculations on dataset")
    parser.add_argument(
        "--dataset_inpath",
        type=str,
        default=None,
        help="Path to the processed data directory containing chk files",
    )
    default_dir_path = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument(
        "--save_dir",
        type=str,
        default=default_dir_path,
        help="Directory to save evaluation results and logs",
    )
    return parser.parse_args()


def main():
    args = parser_helper()
    dataset_inpath = args.dataset_inpath
    # test_name = os.path.basename(dataset_inpath.rstrip('/'))
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    inv_folder_table = build_inv_folder_table(dataset_inpath)
    cc_timing_result = cc_timing(
        dataset_inpath,
        inv_folder_table=inv_folder_table,
        cc_settings=cc_settings_intermediate,
    )

    reduction_result = cc_cycle_reduction_default(
        dataset_inpath,
        inv_folder_table=inv_folder_table,
        cc_settings=cc_settings_chemical_accuracy,
    )

    # we will store results in a dict of lists, then convert to dataframe at the end
    data_to_save = {
        f"{timestamp}_eval_results": {
            "metadata": {
                "dataset_inpath": dataset_inpath,
                "dataset_dirnames": inv_folder_table,
            },
            "cc_cycle_reduction": reduction_result,
            "cc_speedup": cc_timing_result,
        },
    }

    # save to json
    json_path = os.path.join(save_dir, "baseline_result.json")
    # Load existing data if file exists, otherwise start with empty dict
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            existing_data = json.load(f)
    else:
        existing_data = {}

    # Merge new data with existing data
    existing_data.update(data_to_save)

    with open(json_path, "w") as f:
        json.dump(existing_data, f, indent=4)


if __name__ == "__main__":
    main()
