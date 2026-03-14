import pennylane as qml


def alternating_layered_ansatz(params, wires):
    """
    复现论文 Fig. 4 中的 Alternating Layered Ansatz。
    由单比特 Ry 旋转与交替的相邻比特 CZ 门组成。

    :param params: 参数张量，形状要求为 (layers, 2, n_qubits)
    :param wires: 量子比特的索引列表
    """
    layers = params.shape[0]
    n_qubits = len(wires)

    for l in range(layers):
        # 1. 所有的 qubit 都作用 Ry 旋转
        for i, w in enumerate(wires):
            qml.RY(params[l, 0, i], wires=w)

        # 2. 偶数索引的相邻 qubit 作用 CZ 门 (0-1, 2-3, ...)
        for i in range(0, n_qubits - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])

        # 3. 再次在所有的 qubit 上作用 Ry 旋转
        for i, w in enumerate(wires):
            qml.RY(params[l, 1, i], wires=w)

        # 4. 奇数索引的相邻 qubit 作用 CZ 门 (1-2, 3-4, ...)
        for i in range(1, n_qubits - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])