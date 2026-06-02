# explore_ukdale.py
import h5py

def print_hdf5_structure(name, obj):
    """递归打印 HDF5 文件内部所有组和数据集的名称"""
    print(name)

file_path = 'ukdale.h5' # 请确保路径正确

try:
    with h5py.File(file_path, 'r') as f:
        print("正在遍历 HDF5 文件结构...")
        f.visititems(print_hdf5_structure)
    print("结构遍历完成。")
except FileNotFoundError:
    print(f"错误：文件 '{file_path}' 未找到，请检查文件是否在当前目录下。")
except Exception as e:
    print(f"发生错误：{e}")