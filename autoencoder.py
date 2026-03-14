import pennylane as qml
import torch
from ansatz import alternating_layered_ansatz
from data_prep import prepare_psi_1, prepare_psi_2

def get_cost_functions(n_a, n_b):
    """
    工厂函数：根据传入的 n_a 和 n_b 动态创建量子设备和代价函数。
    为了在循环中不断改变系统规模，我们需要在此处动态生成PennyLane设备。
    """
    total_qubits = n_a + n_b
    dev = qml.device("default.qubit", wires=total_qubits)

    @qml.qnode(dev, interface="torch")
    def circuit_global(params, state_idx):
        if state_idx == 1:
            prepare_psi_1()
        else:
            prepare_psi_2()
        alternating_layered_ansatz(params, wires=range(total_qubits))
        return qml.probs(wires=range(n_a, total_qubits))

    @qml.qnode(dev, interface="torch")
    def circuit_local(params, state_idx):
        if state_idx == 1:
            prepare_psi_1()
        else:
            prepare_psi_2()
        alternating_layered_ansatz(params, wires=range(total_qubits))
        return [qml.probs(wires=[w]) for w in range(n_a, total_qubits)]

    def global_cost(params):
        prob_1 = circuit_global(params, state_idx=1)[0]
        prob_2 = circuit_global(params, state_idx=2)[0]
        return (2.0 / 3.0) * (1.0 - prob_1) + (1.0 / 3.0) * (1.0 - prob_2)

    def local_cost(params):
        probs_1_list = circuit_local(params, state_idx=1)
        probs_2_list = circuit_local(params, state_idx=2)
        cl_1 = sum(1.0 - p[0] for p in probs_1_list) / n_b
        cl_2 = sum(1.0 - p[0] for p in probs_2_list) / n_b
        return (2.0 / 3.0) * cl_1 + (1.0 / 3.0) * cl_2

    return global_cost, local_cost