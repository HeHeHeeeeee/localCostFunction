import torch
import time


def train_model(cost_fn, cost_name, total_qubits, layers, learning_rate=0.05, epochs=150):
    """
    使用 PyTorch 的 Adam 优化器训练量子电路，增加 total_qubits 和 layers 参数以支持动态规模。
    """
    print(f"--- 开始训练: {cost_name} (Qubits: {total_qubits}) ---")

    # 论文设定：参数采用均匀随机初始化
    torch.manual_seed(42)
    params = torch.rand((layers, 2, total_qubits), requires_grad=True)
    params.data = params.data * 2 * torch.pi

    opt = torch.optim.Adam([params], lr=learning_rate)

    loss_history = []
    grad_norm_history = []

    start_time = time.time()
    for epoch in range(epochs):
        opt.zero_grad()
        loss = cost_fn(params)
        loss.backward()

        grad_norm = params.grad.norm().item()
        grad_norm_history.append(grad_norm)

        opt.step()
        loss_history.append(loss.item())

        if (epoch + 1) % 30 == 0:  # 减少打印频率以免刷屏
            print(f"Epoch {epoch + 1:3d} | Loss: {loss.item():.6f} | Gradient Norm: {grad_norm:.6f}")

    print(f"训练完成，耗时 {time.time() - start_time:.2f} 秒\n")
    return loss_history, grad_norm_history