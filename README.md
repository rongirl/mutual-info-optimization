# Mutual information optimization


## Building Docker Image
```
docker build -t mutual_info .
```
## Allow local X11 connections
```
xhost local:root
```

## Run the docker container 
```
docker run --rm -v /tmp/.X11-unix:/tmp/.X11-unix \
 -e DISPLAY=$DISPLAY \
 -v $HOME/.Xauthority:/root/.Xauthority \
 --net=host \
 -v <input_path>:/data \
 -v <output_path>:/result mutual_info
```
``<input_path>`` contains an image ``0.png``, a file with initial pose in Open3D format ``trajectory.log`` and a mesh ``simplify.obj`` with textures.
``<output_path>`` will contain a folder with renders and file with final pose. 