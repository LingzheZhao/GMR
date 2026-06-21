import numpy as np
import pickle
from pathlib import Path

def load_robot_motion(motion_file):
    """
    Load robot motion data from a pickle file.
    """

    if motion_file.endswith(".pkl"):
        with open(motion_file, "rb") as f:
            motion_data = pickle.load(f)
            motion_fps = motion_data["fps"]
            motion_root_pos = motion_data["root_pos"]
            # motion_root_rot = motion_data["root_rot"][:, [3, 0, 1, 2]] # from xyzw to wxyz
            motion_root_rot = motion_data["root_rot"] 
            motion_dof_pos = motion_data["dof_pos"]
            motion_local_body_pos = motion_data["local_body_pos"]
            motion_link_body_list = motion_data["link_body_list"]

        return motion_data, motion_fps, motion_root_pos, motion_root_rot, motion_dof_pos, motion_local_body_pos, motion_link_body_list
    
    elif motion_file.endswith(".npz"):
        motion_data = np.load(motion_file, allow_pickle=True)
        motion_fps = motion_data["frequency"]
        motion_root_pos = motion_data["qpos"][ :, 0:3 ]
        # motion_root_rot = motion_data["qpos"][ :, 3:7 ][:, [3, 0, 1, 2]] # from xyzw to wxyz
        motion_root_rot = motion_data["qpos"][ :, 3:7 ]
        motion_dof_pos = motion_data["qpos"][ :, 7:36 ]
        motion_local_body_pos = None
        motion_link_body_list = None

        # print shape of all the data
        print(f"motion_root_pos shape: {motion_root_pos.shape}")
        print(f"motion_root_rot shape: {motion_root_rot.shape}")
        print(f"motion_dof_pos shape: {motion_dof_pos.shape}")        

        return motion_data, motion_fps, motion_root_pos, motion_root_rot, motion_dof_pos, motion_local_body_pos, motion_link_body_list
    
    else:
        raise ValueError(f"Unsupported motion file format: {motion_file}")

def read_task_list(task_file: Path):
    """
    读取任务文件，返回元组列表
    支持两种格式：
    1. 简单路径列表（每行一个路径）
    2. 元组格式（每行用|分隔的5个字段）
    """
    if not isinstance(task_file, Path):
        task_file = Path(task_file)

    if not task_file.exists():
        return []
    
    content = task_file.read_text(encoding="utf-8").strip()
    if not content:
        return []
    
    lines = content.split('\n')
    result = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        if '|' in line:
            # 元组格式：smplx_file_path|tgt_file_path|robot|smplx_folder|tgt_dir
            parts = line.split('|')
            if len(parts) == 5:
                result.append(tuple(parts))
            else:
                print(f"Warning: Invalid line format: {line}")
        else:
            # 简单路径格式
            result.append(line)
    
    return result


