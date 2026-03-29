Make a file called `my_profile.yaml` in the `configs/profile` directory. Then setup the personal paths for dataset path (PyTorch prepared data), dataset inpath (pyscf .chkfiles), and checkpoint path (for saving the model). 

```yaml
dataset_path_prefix: path/to/data (.pt)
dataset_inpath_prefix: path/to/data (.chk)
checkpoint_path: path/to/checkpoint
```
