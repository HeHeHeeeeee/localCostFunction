import pennylane as qml


def prepare_psi_1():
    """
    复现论文 Eq (25):
    |\psi_1> = |0>_A \otimes |0,0,0,...,0>_B  (概率 p_1 = 2/3)

    PennyLane 默认的初始态就是全 |0>，因此在此不需要插入任何门。
    """
    pass


def prepare_psi_2():
    """
    复现论文 Eq (26):
    |\psi_2> = |1>_A \otimes |1,1,0,...,0>_B  (概率 p_2 = 1/3)

    即对前 3 个 qubit (索引为 0, 1, 2) 作用 Pauli-X 门进行翻转。
    """
    qml.PauliX(wires=0)
    qml.PauliX(wires=1)
    qml.PauliX(wires=2)