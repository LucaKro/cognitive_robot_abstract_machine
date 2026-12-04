# Giskard flies Gazebo's X3

Gazebo Harmonic simulates the X3 quadcopter with its multicopter velocity controller;
Giskard steers it through `/X3/cmd_vel` and reads its pose from `/X3/odom`, both carried
by `ros_gz_bridge`.

Needs ROS 2 Jazzy with `ros-jazzy-ros-gz`, the CRAM Python environment, and the X3 model
from Gazebo Fuel, which `gz sim` downloads on first start.

Start Gazebo, the bridge, the robot description and Giskard (`headless:=true` runs
Gazebo without a window):

```bash
ros2 launch x3_gazebo.launch.py
```

Once Giskard reports that it is ready, fly the tour from this folder:

```bash
python3 fly.py
```

The X3 takes off, flies three legs that change its position, height and heading, and
ends low above the blue landing pad.
