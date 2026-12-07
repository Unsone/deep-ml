import torch
import triton
import triton.language as tl

@triton.jit
def fill_kernel(output_ptr, n, value, BLOCK_SIZE: tl.constexpr):
    # 1. 获取当前程序的 ID (相当于 CUDA 中的 blockIdx.x)
    pid = tl.program_id(axis=0)
    
    # 2. 计算当前 block 负责的偏移量 (offsets)
    # 生成 [0, 1, ..., BLOCK_SIZE-1] 并加上 block 的基础偏移
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # 3. 创建掩码 (Mask)，防止越界访问
    # 因为 n 可能不是 BLOCK_SIZE 的整数倍，最后一个 block 可能会有多余的计算
    mask = offsets < n
    
    # 4. 将 value 存储到对应的内存地址
    # 不需要 tl.load，直接将标量 value 广播并写入 output_ptr + offsets
    tl.store(output_ptr + offsets, value, mask=mask)

def fill(n: int, value: float) -> torch.Tensor:
    # 1. 在 GPU 上分配一块未初始化的连续内存
    output = torch.empty(n, device='cuda', dtype=torch.float32)
    
    # 2. 定义每个程序块处理的数据量
    BLOCK_SIZE = 1024
    
    # 3. 计算网格大小 (Grid Size)，使用 triton.cdiv 实现向上取整除法
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    
    # 4. 启动 Kernel
    # 注意：value 是作为普通运行时参数传入的，不会被当作 constexpr 重新编译
    fill_kernel[grid](output, n, value, BLOCK_SIZE)
    
    # 5. 返回结果
    return output