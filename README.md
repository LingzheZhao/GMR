# GMR-galbot: General Motion Retargeting Modified for Galbot 

This repository is a modified version of GMR (General Motion Retargeting), specifically tailored for GALBOT's internal motion capture system BVH data. This library aims to provide a lightweight, efficient, real-time motion retargeting solution that supports multiple robot formats. Please note that this library is designed specifically for retargeting BVH data exported from OptiTrack systems.

## Key Features

- **Real-time Motion Retargeting**: Efficient algorithms for real-time motion conversion
- **Multi-Robot Support**: Compatible with various humanoid robots and configurations
- **OptiTrack Integration**: Seamless integration with OptiTrack motion capture systems
- **Multiple Input Formats**: Support for BVH, SMPL-X, and FBX motion data
- **Visualization Tools**: Built-in MuJoCo-based visualization for motion preview
- **Batch Processing**: Support for processing multiple motion files simultaneously

This repo is licensed under the [MIT License](LICENSE). 

## Repository Structure

- **`assets/`**: Robot model files and configurations
  - Contains URDF, XML, and mesh files for various supported robots
  - Includes robot-specific configuration files and assets
  - Organized by robot manufacturer and model
- **`general_motion_retargeting/`**: Core GMR library implementation
  - Main retargeting algorithms and inverse kinematics solver
  - Robot kinematics models and motion processing utilities
  - Data loaders for different motion capture formats
- **`scripts/`**: Execution scripts for motion retargeting
  - Command-line tools for different retargeting workflows
  - Visualization and analysis utilities


# Installation

To install GMR-galbot for online retargeting in this `gx_loco_deploy` project

```bash
# Activate the virtual environment of gx_loco_deploy project
cd /path/to/project/root
source .venv/bin/activate

# Install GMR
cd thirdparty/GMR-galbot
uv pip install -e .
```

# Human/Robot Motion Data Formulation

To effectively use this library, you should understand the data structures for both human motion input and robot motion output.

## Human Motion Data Structure

Each frame of **human motion data** is represented as a dictionary mapping body part names to their spatial transformations:

```python
human_frame = {
    'body_part_name': {
        'translation': [x, y, z],        # 3D global position
        'rotation': [qw, qx, qy, qz]     # Global rotation quaternion
    }
    # ... for each body part
}
```

Common body parts include: `'Hips'`, `'Spine'`, `'LeftShoulder'`, `'RightShoulder'`, `'LeftElbow'`, `'RightElbow'`, etc.

## Robot Motion Data Structure

Each frame of **robot motion data** is structured as a tuple containing:

```python
robot_frame = (
    base_translation,    # [x, y, z] - Robot base position in world coordinates
    base_rotation,       # [qw, qx, qy, qz] - Robot base orientation quaternion
    joint_positions      # [joint1, joint2, ...] - Joint angles in radians
)
```

### Data Flow Pipeline

1. **Input**: Human motion data (BVH/SMPL-X/FBX) → Parsed into standardized format
2. **Processing**: Inverse kinematics solver → Maps human poses to robot joint configurations
3. **Output**: Robot motion data → Compatible with robot control systems and simulators

The retargeting process handles:
- **Scale adaptation**: Adjusting for different body proportions
- **Kinematic constraints**: Respecting robot joint limits and capabilities  
- **Contact preservation**: Maintaining ground contact and balance
- **Motion smoothing**: Filtering out unrealistic rapid movements



# Usage

Use this command **only** for standalone online-retargeting tests.

For integration, see `gx_loco_deploy/examples/track_v4/retarget_mp.py`, which runs online retargeting as a subprocess and streams real-time retargeted results to the main project.

## Retargeting from FBX (OptiTrack) to Robot

We provide the script to use OptiTrack MoCap data for real-time streaming and retargeting.

Usually you will have two computers, one is the server that installed with Motive (Desktop APP for OptiTrack) and the other is the client that installed with GMR.

Find the server ip (the computer that installed with Motive) and client ip (your computer). Set the streaming as follows:

![OptiTrack Streaming](./assets/optitrack.png)

And then run:
```bash
python scripts/optitrack_to_robot.py --server_ip <server_ip> --client_ip <client_ip> --use_multicast False --robot unitree_g1
```
You should see the visualization of the retargeted robot motion in a MuJoCo window.


# Acknowledgement

Our IK solver is built upon [mink](https://github.com/kevinzakka/mink) and [MuJoCo](https://github.com/google-deepmind/mujoco). Our visualization is built upon [MuJoCo](https://github.com/google-deepmind/mujoco). The human motion data we support includes [AMASS](https://amass.is.tue.mpg.de/), [OMOMO](https://github.com/lijiaman/omomo_release), and [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset).
