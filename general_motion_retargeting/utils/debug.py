from scipy.spatial.transform import Rotation as R
import numpy as np
from general_motion_retargeting.utils.convert2smplx import process_272_to_smplx_dict, convert_smpl85_to_smplx_dict

smplx_file = "/home/lidanshi/datasets/MotionMillion/motion_272rpr/MotionLLAMA/humansc3d/train/s01/standard_smplx/002.npy"
data272 = np.load(smplx_file, allow_pickle=True)
data = process_272_to_smplx_dict(data272)