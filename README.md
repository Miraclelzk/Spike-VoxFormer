# Energy-Efficient 3D Classification with purely Sparse Spiking Voxel Transformer

Inspired by the success of SpConv in enhancing network efficiency, we introduce the Spike-VoxFormer framework. This architecture leverages the advantages of sparse tensor processing, specifically designed for 3D point clouds.

![](fig/fig1.png)



## Preparation

### Installation Prerequisites

- Python 3.8
- CUDA 11.8
- PyTorch 2.1.2
- timm 0.5.4
- torch_scatter
- [pytorch_geometric>=1.6.0](https://pytorch-geometric.readthedocs.io/en/latest/)
- sklearn, yaml, h5py
- [spikingjelly](https://github.com/fangwei123456/spikingjelly) 0.0.0.0.14

```
pip install torch_geometric
pip install torch-scatter -f https://pytorch-geometric.com/whl/torch-2.1.2+cu118.html
pip install torch-sparse -f https://pytorch-geometric.com/whl/torch-2.1.2+cu118.html
pip install torch-cluster -f https://pytorch-geometric.com/whl/torch-2.1.2+cu118.html
pip install torch-geometric
pip install timm==0.5.4
pip install scikit-learn
pip install h5py
pip install pyyaml
pip install tqdm
pip install spikingjelly
pip install cupy-cuda11x
```

### Data Preparation

- Download the processed ModelNet40 dataset for **Spike-VoxFormer**  from [here](https://drive.google.com/drive/folders/1PwKuGN3SLJd1GsSg3G8XgMP783v_ON3F?usp=drive_link). Or you can download the offical ModelNet from [here](https://shapenet.cs.stanford.edu/media/modelnet40_normal_resampled.zip), and process it by yourself.

- Download the official ScanObjectNN dataset from [here](http://103.24.77.34/scanobjectnn).

- The data is expected to be in the following file structure:

  ```
  |-- data/
      |-- ModelNet40/
          |-- modelnet40_shape_names.txt
          |-- modelnet_train.txt
          |-- modelnet_test.txt
          |-- modelnet40_train_8192pts_fps.dat
          |-- modelnet40_test_8192pts_fps.dat
      |-- ScanObjectNN/
          |-- main_split/
              |-- training_objectdataset_augmentedrot_scale75.h5
              |-- test_objectdataset_augmentedrot_scale75.h5
  ```



## Usage

#### Train

```
bash tool/train.sh EXP_NAME CONFIG_PATH
```

For example, to train Spike-VoxFormer model with MS-LIF-T2 as base model on the ModelNet40 dataset:

```
bash tool/train_2.sh vox-Spikeformer-MN-MS-LIF-T2 config/ModelNet40/vox_spikeformer_ms.yaml
```

#### Test

```
bash tool/test.sh EXP_NAME CONFIG_PATH
```

For example, to test Spike-VoxFormer model with MS-LIF-T2 as base model on the ModelNet40 dataset:

```
bash tool/train_2.sh vox-Spikeformer-MN-MS-LIF-T2 config/ModelNet40/vox_spikeformer_ms.yaml
```



## Visualization Results

- **Visualization of average 3D spiking responses from different spiking layers in Spike-VoxFormer.**

![](fig/fig2.png)



## Citation



## Acknowledgements

Our code is inspired by [p2p](https://github.com/wangzy22/P2P),  [spikingjelly](https://github.com/fangwei123456/spikingjelly).