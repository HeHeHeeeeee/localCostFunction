import matplotlib.pyplot as plt
from train import train_model
from autoencoder import get_cost_functions

# =========================================================================
# ⚠️ 内存与物理极限警告 ⚠️
# 你的机器拥有 64GB 内存。对于态矢量模拟（StateVector），内存需求随比特数呈 2^N 指数增长。
# 28 个 Trash Qubits + 1 个 System Qubit = 29 个 Qubits。
# 一个单精度态矢量约占用 8.5GB，反向传播（Backprop）在 PyTorch 中需要额外保存计算图，
# 峰值内存通常达到 30GB~50GB，这恰好是 64GB 内存的极限所在。
# 因此，我为你将测试范围平滑过渡到本地物理内存的最大承载能力（N_B = 28）。
# =========================================================================
NB_LIST = [10, 15, 20, 22, 24, 26]

N_A = 1
LAYERS = 2  # 原论文说明的拟设层数
EPOCHS = 1000
LR = 0.05


def main():
    print("=" * 60)
    print(f" 批量复现 Barren Plateaus 现象 (论文 Fig. 5)")
    print(f" 测试的 N_B 列表: {NB_LIST}")
    print("=" * 60 + "\n")

    for idx, n_b in enumerate(NB_LIST):
        total_qubits = N_A + n_b
        print(f">>> 正在初始化环境 N_B = {n_b} (Total Qubits = {total_qubits})...")

        # 动态生成特定 qubit 数量的设备和代价函数
        global_cost, local_cost = get_cost_functions(N_A, n_b)

        loss_g, grad_g = train_model(
            global_cost, "Global Cost", total_qubits, LAYERS, LR, EPOCHS
        )
        loss_l, grad_l = train_model(
            local_cost, "Local Cost", total_qubits, LAYERS, LR, EPOCHS
        )

        # --- 绘图排版 ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        ax_loss = axes[0]
        ax_grad = axes[1]

        # 绘制 Loss
        ax_loss.plot(loss_g, label='Global Cost', color='#e74c3c', linewidth=2)
        ax_loss.plot(loss_l, label='Local Cost', color='#3498db', linewidth=2)
        ax_loss.set_title(f'Cost Value (Trash $N_B$={n_b})', fontsize=14)
        ax_loss.set_xlabel('Iterations')
        ax_loss.set_ylabel('Cost')
        ax_loss.set_yscale('log')
        ax_loss.legend()

        # 绘制 Grad (为了清晰看到指数级衰减，梯度坐标轴也采用对数比例)
        ax_grad.plot(grad_g, label='Global Grad Norm', color='#e74c3c', linewidth=2, alpha=0.8)
        ax_grad.plot(grad_l, label='Local Grad Norm', color='#3498db', linewidth=2, alpha=0.8)
        ax_grad.set_title(f'Gradient L2 Norm (Trash $N_B$={n_b})', fontsize=14)
        ax_grad.set_xlabel('Iterations')
        ax_grad.set_ylabel('Gradient Norm')
        ax_grad.set_yscale('log')
        ax_grad.legend()

        plt.tight_layout()
        # 按照用户要求动态生成图片名称
        filename = f"barren_plateaus_comparison_TOTAL_QUBITS_{total_qubits}_N_B_{n_b}_LAYERS_{LAYERS}.png"
        plt.savefig(filename, dpi=300)
        print(f"✨ 实验对比图已成功生成并保存为：{filename}\n")

        plt.close(fig)  # 强制关闭图像释放 matplotlib 内存，为下一次指数级规模做准备


if __name__ == "__main__":
    main()