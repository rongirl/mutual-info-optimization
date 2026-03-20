# Mutual information optimization


A fast, Numba-accelerated implementation of mutual information-based 6-DoF camera pose optimization against a textured 3D mesh. 
This algorithm finds the optimal camera pose by maximizing mutual information between a real image and a rendered view of the 3D model.

<div align="center">
  <img src="./assets/before.png" alt="Initial render" width="33%">
  <img src="./assets/original.png" alt="Real image" width="33%">
  <img src="./assets/after.png" alt="Optimized render" width="33%">
  <br>
  <em>Render before optimization → Real image → Render after optimization</em>
</div>

## 📖 About

This repository provides an implementation of the paper [Image-to-Geometry Registration: a Mutual Information Method exploiting Illumination-related Geometric Properties](http://vcg.isti.cnr.it/Publications/2009/CDPS09).
The algorithm was **originally implemented in [MeshLab](https://www.meshlab.net/)**. This standalone version is **optimized with Numba** for faster execution.


## 🚀 Quick Start

### Option 1: Run with Python (3.10+)

```bash
# Install dependencies
pip install -r requirements.txt

# Run optimization
python main.py
````
### Option 2: Run with Docker
#### Build Docker Image

```
docker build -t mutual_info .
```
#### Allow local X11 connections
```
xhost local:root
```

#### Run the docker container 
```
docker run --rm -v /tmp/.X11-unix:/tmp/.X11-unix \
 -e DISPLAY=$DISPLAY \
 -v $HOME/.Xauthority:/root/.Xauthority \
 --net=host \
 -v <input_path>:/data \
 -v <output_path>:/result mutual_info
```
``<input_path>`` contains an image, a file with initial pose in Open3D format ``.log`` and a mesh.
``<output_path>`` will contain a folder with renders and file with final pose. 

## ⚙️ Configuration Example 
All settings are defined in a configuration file. The algorithm uses two configuration files. Examples can be found in:
```mutual_info_optimization/configs/dataset/d456.yaml```, ```mutual_info_optimization/configs/mutual_info/default.yaml```

## 📓 Try the example notebook 
This demonstration ```example.ipynb``` includes an example showing how to optimize the camera pose with a visual comparison between the render before and after optimization.
You can download the example data [here](https://drive.google.com/file/d/1qhTNoCX-8z1z_wnqRCHDwoKd5bFhdX0F/view?usp=sharing).
