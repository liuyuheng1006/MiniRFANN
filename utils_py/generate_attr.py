import numpy as np
import os.path as osp
import argparse

args_parse = argparse.ArgumentParser()
args_parse.add_argument('--save_dir', type=str, default='./paper_attr')
args_parse.add_argument('--low', type=int, default=0)
args_parse.add_argument('--high', type=int, default=10000)
args_parse.add_argument('--size', type=int, default=1000000)

args = args_parse.parse_args()

save_dir = args.save_dir
low = args.low
high = args.high
size = args.size

random_int_vector = np.random.randint(low=low, high=high, size=size, dtype=np.int32)
np.save(osp.join(save_dir, f'attr_int32_low{low}_high{high}.npy'), random_int_vector)
print(f"整数文件已保存为attribute_int32_low{low}_high{high}.npy")