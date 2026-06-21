import numpy as np
import smplx
from general_motion_retargeting.utils.convert_2722smplx import process_272_to_smplx_dict

if __name__ == "__main__":
    file_path = "/home/chenghuailin/datasets/MotionMillion/motion_272rpr/MotionLLAMA/humansc3d/train/s01/standard_smplx/001.npy"
    smplx_data_272 = np.load(file_path) # (N, 272)
    smplx_data = process_272_to_smplx_dict(smplx_data_272)

    # data representation
    # representation: 272 dim
    # :2 local xz velocities of root, no heading, can recover translation
    # 2:8  heading angular velocities, 6d rotation, can recover heading
    # 8:8+3*njoint local position, no heading, all at xz origin
    # 8+3*njoint:8+6*njoint local velocities, no heading, all at xz origin, can recover local postion
    # 8+6*njoint:8+12*njoint local rotations, 6d rotation, no heading, all frames z+

    


