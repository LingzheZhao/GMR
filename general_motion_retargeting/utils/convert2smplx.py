import numpy as np
import torch
import torch.nn.functional as F
import os
import argparse
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting.utils.face_z_align_util import rotation_6d_to_matrix, matrix_to_axis_angle

def findAllFile(base, endswith='.npy'):
    """查找所有指定后缀的文件"""
    file_path = []
    for root, ds, fs in os.walk(base, followlinks=True):
        for f in fs:
            fullname = os.path.join(root, f)
            if fullname.endswith(endswith):
                file_path.append(fullname)
    return file_path

def accumulate_rotations(relative_rotations):
    """Accumulate relative rotations to get the overall rotation"""
    R_total = [relative_rotations[0]]
    for R_rel in relative_rotations[1:]:
        R_total.append(np.matmul(R_rel, R_total[-1]))
    return np.array(R_total)

def recover_from_local_rotation(final_x, njoint=22):
    """从272维表示恢复为85维SMPL数据"""
    nfrm, _ = final_x.shape
    rotations_matrix = rotation_6d_to_matrix(torch.from_numpy(final_x[:,8+6*njoint:8+12*njoint]).reshape(nfrm, -1, 6)).numpy()
    global_heading_diff_rot = final_x[:,2:8]
    velocities_root_xy_no_heading = final_x[:,:2]
    positions_no_heading = final_x[:, 8:8+3*njoint].reshape(nfrm, -1, 3)
    height = positions_no_heading[:, 0, 1]

    global_heading_rot = accumulate_rotations(rotation_6d_to_matrix(torch.from_numpy(global_heading_diff_rot)).numpy())
    inv_global_heading_rot = np.transpose(global_heading_rot, (0, 2, 1))
    
    rotations_matrix[:,0,...] = np.matmul(inv_global_heading_rot, rotations_matrix[:,0,...])
    velocities_root_xyz_no_heading = np.zeros((velocities_root_xy_no_heading.shape[0], 3))
    velocities_root_xyz_no_heading[:, 0] = velocities_root_xy_no_heading[:, 0]
    velocities_root_xyz_no_heading[:, 2] = velocities_root_xy_no_heading[:, 1]
    velocities_root_xyz_no_heading[1:, :] = np.matmul(inv_global_heading_rot[:-1], velocities_root_xyz_no_heading[1:, :,None]).squeeze(-1)
    
    root_translation = np.cumsum(velocities_root_xyz_no_heading, axis=0)
    root_translation[:, 1] = height

    # convert to smplx 85-dim
    nfrm, njoint, _, _ = rotations_matrix.shape
    axis_angle = matrix_to_axis_angle(torch.from_numpy(rotations_matrix)).numpy().reshape(nfrm, -1)
    smpl_85 = np.concatenate([axis_angle, np.zeros((nfrm, 6)), root_translation, np.zeros((nfrm, 10))], axis=-1)
    
    return smpl_85

def convert_smpl85_to_smplx_dict(smpl_85_data):

    n_frames = smpl_85_data.shape[0]
    smpl_rotations = smpl_85_data[:, :66]        
    translation = smpl_85_data[:, 72:75]
    betas = smpl_85_data[:, 75:85]

    # smplx_poses = np.zeros((n_frames, 165))
    smplx_poses = np.zeros((n_frames, 63))
    smplx_poses[:, :63] = smpl_rotations[:, 3:66]  # 21关节 × 3 = 63维

    # transform axises
    smpl_rotations, translation = transform_axis( smpl_rotations, translation )
    
    # smplx_data
    smplx_data = {
        "trans": translation.astype(np.float32),                        # (n_frames, 3)
        "root_orient": torch.from_numpy(smpl_rotations[:, :3]).float(), # (n_frames, 3)
        "pose_body": smplx_poses.astype(np.float32),                    # (n_frames, 63)
        "betas": betas.astype(np.float32),                                # (10,)
        "gender": np.array("neutral"),                                  # scalar string
        "mocap_frame_rate": np.array(30.0, dtype=np.float32),           # scalar float

        # SMPL-X extra
        "pose_hand": np.zeros((n_frames, 90), dtype=np.float32),
        "pose_jaw": np.zeros((n_frames, 3), dtype=np.float32),
        "expression": np.zeros((n_frames, 10), dtype=np.float32),
    }

    return smplx_data

def transform_axis( rotvec, trans ):

    rotation_matrix = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    # rotation_matrix = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    rotation_inv_quat = R.from_matrix(rotation_matrix).inv().as_quat(scalar_first=True)

    rotvec_adapted = np.zeros_like(rotvec)
    trans_adapted = np.zeros_like(trans)

    for frame in range(rotvec.shape[0]):

        for i in range( rotvec.shape[1] // 3 ):
            quat_data = R.from_rotvec(rotvec[ frame, 3*i:3*i+3 ]).as_quat(scalar_first=True)
            orientation = utils.quat_mul(rotation_quat, quat_data)
            # orientation = utils.quat_mul(orientation, rotation_inv_quat)
            orientation = R.from_quat(orientation, scalar_first=True).as_rotvec()
            rotvec_adapted[ frame, 3*i:3*i+3 ] = orientation

        position = trans[frame] @ rotation_matrix.T 
        trans_adapted[frame] = position

    return rotvec_adapted, trans_adapted


def convert_smpl85_to_smplx_plugin_format(smpl_85_data, output_path):
    """将SMPL的85维数据转换为SMPL-X插件所需的格式"""
    n_frames = smpl_85_data.shape[0]
    
    smpl_rotations = smpl_85_data[:, :66]        
    translation = smpl_85_data[:, 72:75]         

    smplx_poses = np.zeros((n_frames, 165))
    smplx_poses[:, :63] = smpl_rotations[:, :63]  # 21关节 × 3 = 63维

    np.savez(
        output_path,
        trans=translation.astype(np.float32),
        poses=smplx_poses.astype(np.float32),
        betas=np.zeros(10, dtype=np.float32),
        gender=np.array("neutral"),
        mocap_frame_rate=np.array(30.0),
        # 补上SMPL-X特定的参数
        pose_hand=np.zeros((n_frames, 90), dtype=np.float32),
        pose_jaw=np.zeros((n_frames, 3), dtype=np.float32),
        expression=np.zeros((n_frames, 10), dtype=np.float32),
        root_orient = torch.from_numpy(smpl_rotations[:, :3]).float()
    )
    
    print(f"转换完成! SMPL: {smpl_85_data.shape} -> SMPL-X: {smplx_poses.shape}")
    return True

def process_272_to_smplx_dict(data_272):
    """处理单个272维文件"""
    # 272 -> SMPL85
    smpl_85_data = recover_from_local_rotation(data_272)

    # SMPL85 -> SMPLX dict
    smplx_data = convert_smpl85_to_smplx_dict(smpl_85_data)

    return smplx_data

def process_single_file(data_272_path, output_npz_path):
    """处理单个272维文件，并存为SMPL-X插件格式"""
    # 272 -> SMPL85
    data_272 = np.load(data_272_path)
    smpl_85 = recover_from_local_rotation(data_272)
    
    # 转换为SMPL-X插件格式并保存
    convert_smpl85_to_smplx_plugin_format(smpl_85, output_npz_path)
    
    # 保存SMPL85
    np.save(output_npz_path.replace('.npz', '.npy'), smpl_85)
    
    return True

def process_directory(input_dir, output_dir):
    """处理整个目录的文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    for data_path in tqdm(findAllFile(input_dir, endswith='.npy')):
        data_272 = np.load(data_path)
        smpl_85 = recover_from_local_rotation(data_272)
        
        base_name = os.path.splitext(os.path.basename(data_path))[0]
        output_path = os.path.join(output_dir, base_name + '_smplx.npz')
        
        # 转换为SMPL-X插件格式
        convert_smpl85_to_smplx_plugin_format(smpl_85, output_path)
        
        # 保存SMPL85
        np.save(os.path.join(output_dir, base_name + '.npy'), smpl_85)
    
    print(f"处理完成! 输出目录: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='从272维表示转换为SMPL-X插件格式')
    parser.add_argument('--input', type=str, required=True, help='输入路径（文件或目录）')
    parser.add_argument('--output', type=str, help='输出路径（文件或目录）')
    parser.add_argument('--mode', type=str, choices=['file', 'dir'], default='dir', 
                       help='处理模式：file（单个文件）或 dir（整个目录）')
    
    args = parser.parse_args()
    
    if args.mode == 'file':
        # 处理单个文件
        if args.output is None:
            args.output = args.input.replace('.npy', '_smplx.npz')
        
        process_single_file(args.input, args.output)
        print(f"单个文件处理完成: {args.input} -> {args.output}")
        
    else:
        # 处理整个目录
        if args.output is None:
            args.output = args.input + "_smplx_plugin_ready"
        
        process_directory(args.input, args.output)
        print(f"目录处理完成: {args.input} -> {args.output}")