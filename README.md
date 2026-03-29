<div align="center"><h1>Coupled Cluster con MōLe: Molecular Orbital Learning for Neural Wavefunctions</h1></div>


<div align="center">
  <strong>Egsmole is a Python package for molecular orbital learning using equivariant graph neural networks.</strong>
</div>
<!-- <div align="center">
  <a href="https://github.com/your-repo-link">GitHub Repository</a>
    ·
    <a href="https://egsmole.readthedocs.io/en/latest/">Documentation</a>
    ·
    <a href="https://example.com">Example Link</a>
    ·
    <a href="https://example.com">Contact</a>
</div> -->



## Overview
Egsmole is a Python package designed for molecular orbital learning using equivariant graph neural networks. It provides a framework for training and evaluating CCSD T2 amplitudes based on molecular geometry, with equivariant representations of molecular orbitals.

## Installation
To install Egsmole, you can use uv. To get uv, please perform the following:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Then, you can install Egsmole using the following command:
```bash
uv sync
```
Adding `--all-groups` will include the gpu4pyscf package for GPU accelerated PySCF calculations (dataset preparation and evaluation). To run the rest of the scripts, either run `source .venv/bin/activate` to activate the virtual environment, or prefix commands with `uv run`, e.g., `uv run python train.py`.


## Profile setup
Start by making your own profile config through:
```bash
cp configs/profile/{my_profile_template,my_profile}.yaml
```
and edit `dataset_path_prefix` to where the binarized data will be stored. Pick a directory with enough space (the full binarized data can take up to ~2TB), and quick read access, since we will be reading from it during training (every batch). 


## Data Preparation
#### Phase 1:
After done installing Egsmole, and setting up the profile, you need to prepare the data (QM7) for training. Start by running the the first phase of data preparation,
```bash
python scripts/qm7_toxyz.py
```

You can choose to run smaller subset, by specifying `--length=XX`, and/or randomized subset, by adding `--random`. This will only prepare xyz files (and downloads qm7 data if not already downloaded). 

In case you are running a custom dataset (not all of qm7), you will have to append these new dataset directory names onto your run from command line, or by editing the configs. For example, if you are running a random subset of 10 molecules, you can add the following to your command line:
```bash
dataset.dataset_path=/path/to/your/dataset/qm7_10_random/ 
dataset.dataprep.xyz_path=/path/to/your/dataset/qm7_10_random/qm7_10_random.xyz
```
or to the `configs/default.yaml` file:
```yaml
dataset:
  dataset_path: ${profile.dataset_path_prefix}/qm7_10_random/
  dataprep:
    xyz_path: ${dataset.dataset_path}/qm7_10_random/qm7_10_random.xyz
```

#### Phase 2:
Then you will need to prepare data for training, which can be done using the following command:
```bash
python scripts/dataprep.py
```
Currently, this step is not parallelized, and preferred to run on GPU with GPU4PySCF.

## Training
Then starting training will be as simple as:
```bash
python scripts/train.py
```
If running on the cluster, you can use the provided `ssubmit_train.sh` script, which will run on a single/multi GPU if you specify the appropriate resources in the script. 

### Experiments
To test experiments, you can add `+experiment=path/to/experiment` to the command line. For example:
```bash
python scripts/train.py +experiment=readout_type/t2_diff
```
to test the readout type of T2 difference (between CCSD and MP2). Multiple changes can be added with `+experiment=[path/to/experiment1,path/to/experiment2]`. If done with `--multirun`, it will sweep over the different experiments. 
You can also specify other hyperparameters such as the number of epochs, max time, etc., through the command line or in the configuration file. For example:
```bash
python scripts/train.py +experiment=readout_type/t2_diff trainer.num_epochs=50 trainer.max_time=4 trainer.scheduler.params.gamma=0.2
```
Note that `batch_size` > 1 doesn't work at the moment.

## Evaluation
After training your model, you can evaluate its performance on a test dataset. This can be done using the following command:
```bash
python scripts/eval.py --checkpoint_dir_path=path/to/checkpoint --dataset_paths=path/to/test_dataset --prep_data
```
You have to specify path to your checkpoint through `--checkpoint`. If `--dataset_paths` is empty, it will use whatever path it finds in the checkpoint (normally dataset path used during training/validation stage). If `--prep_data` is specified, it will prepare the data (second phase) before evaluation.

## Test Dataset
All test datasets are placed in `eval/geometries/` directory. To prepare the data,
```bash
python eval/from_geometries_maker.py --input-xyz=eval/geometries/
```
which will prepare all xyz files in that directory. 

## Development

### Code Quality and Standards

This repository uses the following tools to ensure code quality and consistency:

- **Black**: Code formatter
- **isort**: Import sorter
- **flake8**: Linter
- **mypy**: Static type checker
- **pytest**: Testing framework
- **pre-commit**: Automates running these tools before each commit

### Setup

Install pre-commit hooks:
   ```bash
   uv run pre-commit install
   ```

### Usage

- To check formatting and linting manually:
  ```bash
  uv run ruff format
  ```
- Pre-commit will run these checks automatically before each commit.

### Running tests

Install the dev dependencies (includes `pytest`):
```bash
uv sync --group dev
```

Run the full test suite:
```bash
uv run python -m pytest
```

Run a single test file:
```bash
uv run python -m pytest tests/test_trainer_smoke.py
```

The single-molecule PySCF overfit test is intentionally gated because it is an
integration-style test and requires a GPU:
```bash
RUN_OVERFIT=1 uv run python -m pytest tests/test_overfit.py
```
