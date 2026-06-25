# app.py
# Streamlit app:
# Quantum-Assisted Hidden Symmetry Discovery for Group-Action SIR
#
# 권장 설치:
# pip install streamlit numpy pandas matplotlib
#
# 선택 설치:
# pip install qiskit
#
# 실행:
# streamlit run app.py

import textwrap
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# 0. Display helpers
# ============================================================

def md(text: str):
    """Prose-only markdown helper. 수식은 넣지 말고 st.latex(eq) 사용."""
    st.markdown(textwrap.dedent(text).strip())


def eq(latex: str):
    """Safe LaTeX display."""
    st.latex(latex)


# ============================================================
# 1. Basic utilities
# ============================================================

def int_to_bits(x: int, n: int) -> np.ndarray:
    """little-endian bit vector: bit i is coefficient of 2^i."""
    return np.array([(x >> i) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_int(bits: np.ndarray) -> int:
    out = 0
    for i, b in enumerate(bits):
        out |= (int(b) & 1) << i
    return int(out)


def int_to_bin(x: int, n: int) -> str:
    """big-endian display string."""
    return format(int(x), f"0{n}b")


def parity(x: int) -> int:
    return int(x.bit_count() % 2)


def dot_mod2_int(a: int, b: int) -> int:
    return parity(a & b)


def all_states(n: int) -> List[int]:
    return list(range(2 ** n))


# ============================================================
# 2. Partitions induced by group action
# ============================================================

def pair_orbits_from_s(n: int, s: int) -> List[List[int]]:
    """
    For G = (Z_2)^n and K = {0, s}, the K-orbits are {y, y xor s}.
    If s=0, this degenerates to singleton full slicing.
    """
    states = all_states(n)
    visited = set()
    orbits = []

    for y in states:
        if y in visited:
            continue

        if s == 0:
            orbit = [y]
        else:
            orbit = sorted([y, y ^ s])

        for z in orbit:
            visited.add(z)
        orbits.append(orbit)

    return orbits


def full_partition(n: int) -> List[List[int]]:
    return [[y] for y in all_states(n)]


def random_pair_partition(n: int, rng: np.random.Generator) -> List[List[int]]:
    states = np.array(all_states(n))
    rng.shuffle(states)
    return [
        sorted([int(states[i]), int(states[i + 1])])
        for i in range(0, len(states), 2)
    ]


def partition_to_dataframe(partition: List[List[int]], n: int) -> pd.DataFrame:
    rows = []
    for idx, cell in enumerate(partition):
        rows.append(
            {
                "slice_id": idx,
                "states_decimal": cell,
                "states_binary": ", ".join(int_to_bin(x, n) for x in cell),
                "slice_size": len(cell),
            }
        )
    return pd.DataFrame(rows)


def make_wrong_s(n: int, true_s: int, rng: np.random.Generator) -> int:
    candidates = [x for x in range(1, 2 ** n) if x != true_s]
    return int(rng.choice(candidates))


# ============================================================
# 3. GF(2) linear algebra for Simon recovery
# ============================================================

def gf2_rref(A: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """
    Reduced row echelon form over F_2.
    Returns RREF matrix and pivot columns.
    """
    A = (A.copy().astype(np.uint8) % 2)
    m, n = A.shape
    pivots = []
    r = 0

    for c in range(n):
        pivot_rows = np.where(A[r:, c] == 1)[0]
        if len(pivot_rows) == 0:
            continue

        p = r + int(pivot_rows[0])
        if p != r:
            A[[r, p]] = A[[p, r]]

        for i in range(m):
            if i != r and A[i, c] == 1:
                A[i, :] ^= A[r, :]

        pivots.append(c)
        r += 1
        if r == m:
            break

    return A, pivots


def gf2_nullspace(A: np.ndarray, n: int) -> Tuple[List[np.ndarray], int, np.ndarray, List[int]]:
    """
    Compute a basis of nullspace {v: A v = 0 mod 2}.
    Rows of A are equations z_i · v = 0 mod 2.
    """
    if A.size == 0:
        basis = []
        for j in range(n):
            v = np.zeros(n, dtype=np.uint8)
            v[j] = 1
            basis.append(v)
        return basis, 0, A, []

    R, pivots = gf2_rref(A)
    rank = len(pivots)
    free_cols = [j for j in range(n) if j not in pivots]
    basis = []

    for free in free_cols:
        v = np.zeros(n, dtype=np.uint8)
        v[free] = 1

        for row_idx, pivot_col in enumerate(pivots):
            val = 0
            for c in free_cols:
                if R[row_idx, c] == 1 and v[c] == 1:
                    val ^= 1
            v[pivot_col] = val

        basis.append(v)

    return basis, rank, R, pivots


def sample_simon_measurements(
    n: int,
    s: int,
    shots: int,
    rng: np.random.Generator,
) -> List[int]:
    """
    Ideal Simon measurement model.
    Simon algorithm returns z uniformly from the orthogonal subspace:
    z · s = 0 mod 2.
    """
    candidates = [z for z in all_states(n) if dot_mod2_int(z, s) == 0]
    return [int(rng.choice(candidates)) for _ in range(shots)]


def recover_s_from_zs(n: int, zs: List[int]) -> Dict:
    """
    Recover hidden string s from equations z_i · s = 0.
    In the ideal Simon setting, enough independent equations give rank n-1,
    so the nullspace is 1-dimensional and generated by s.
    """
    if len(zs) == 0:
        A = np.zeros((0, n), dtype=np.uint8)
    else:
        A = np.vstack([int_to_bits(z, n) for z in zs]).astype(np.uint8)

    basis, rank, R, pivots = gf2_nullspace(A, n)
    basis_ints = [bits_to_int(v) for v in basis]

    if len(basis) == 1:
        est_s = basis_ints[0]
        status = "unique"
    else:
        est_s = None
        status = "ambiguous"

    return {
        "A": A,
        "rank": rank,
        "nullity": len(basis),
        "basis_bits": basis,
        "basis_ints": basis_ints,
        "est_s": est_s,
        "status": status,
        "rref": R,
        "pivots": pivots,
    }


# ============================================================
# 4. Optional Qiskit statevector check
# ============================================================

def qiskit_available() -> bool:
    try:
        import qiskit  # noqa: F401
        return True
    except Exception:
        return False


def simon_function_table(n: int, s: int) -> np.ndarray:
    """
    Construct a canonical 2-to-1 Simon function:
    f(x) = min(x, x xor s).
    This satisfies f(x)=f(x xor s), and is distinct across cosets.
    """
    f = np.zeros(2 ** n, dtype=np.int64)
    for x in all_states(n):
        f[x] = min(x, x ^ s)
    return f


def try_qiskit_distribution(n: int, s: int):
    """
    Build an explicit Simon circuit using a full unitary oracle.
    This is only for small n because the oracle matrix is size 2^(2n).
    """
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        try:
            from qiskit.circuit.library import UnitaryGate
        except Exception:
            from qiskit.extensions import UnitaryGate

        f = simon_function_table(n, s)
        total_qubits = 2 * n
        dim = 2 ** total_qubits
        U = np.zeros((dim, dim), dtype=complex)

        # Qiskit little-endian basis convention:
        # index = x + (b << n)
        for x in range(2 ** n):
            fx = int(f[x])
            for b in range(2 ** n):
                col = x + (b << n)
                row = x + ((b ^ fx) << n)
                U[row, col] = 1.0

        oracle_gate = UnitaryGate(U, label="U_f")
        qc = QuantumCircuit(total_qubits)
        input_qubits = list(range(n))
        all_qubits = list(range(total_qubits))

        qc.h(input_qubits)
        qc.append(oracle_gate, all_qubits)
        qc.h(input_qubits)

        sv = Statevector.from_instruction(qc)
        probs = sv.probabilities()

        input_probs = np.zeros(2 ** n)
        mask = (1 << n) - 1
        for idx, prob in enumerate(probs):
            x = idx & mask
            input_probs[x] += prob

        return qc, input_probs, None

    except Exception as e:
        return None, None, str(e)


# ============================================================
# 5. Toy inverse regression data and SIR
# ============================================================

def orthonormal_basis(p: int, d: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(p, d))
    Q, _ = np.linalg.qr(A)
    return Q[:, :d]


def generate_toy_inverse_regression_data(
    n_bits: int,
    p: int,
    d: int,
    hidden_s: int,
    sample_size: int,
    signal_strength: float,
    noise_sigma: float,
    rng: np.random.Generator,
) -> Dict:
    """
    Toy model:

    Y ~ Uniform((Z_2)^n)
    Z = m(Y) + epsilon
    epsilon ~ N(0, sigma^2 I_p)

    The inverse regression curve m satisfies:
    m(y) = m(y xor hidden_s)

    Hence K_m = {0, hidden_s} is the hidden stabilizer subgroup.
    """
    N_states = 2 ** n_bits
    orbits = pair_orbits_from_s(n_bits, hidden_s)
    B = orthonormal_basis(p, d, rng)

    coeff = rng.normal(size=(len(orbits), d))
    coeff -= coeff.mean(axis=0, keepdims=True)
    coeff_std = coeff.std(axis=0, keepdims=True) + 1e-8
    coeff = coeff / coeff_std

    m = np.zeros((N_states, p))
    orbit_id_of_state = {}

    for oid, orbit in enumerate(orbits):
        mean_vec = signal_strength * (B @ coeff[oid, :])
        for y in orbit:
            m[y, :] = mean_vec
            orbit_id_of_state[y] = oid

    m -= m.mean(axis=0, keepdims=True)

    Y = rng.integers(low=0, high=N_states, size=sample_size)
    Z = m[Y, :] + noise_sigma * rng.normal(size=(sample_size, p))

    return {
        "Y": Y,
        "Z": Z,
        "m": m,
        "B_true": B,
        "orbits": orbits,
        "orbit_id_of_state": orbit_id_of_state,
        "coeff": coeff,
    }


def sir_matrix_from_partition(
    Z: np.ndarray,
    Y: np.ndarray,
    partition: List[List[int]],
) -> np.ndarray:
    """
    Sample SIR matrix:

    M_hat = sum_h p_h m_h m_h^T

    Here Z is already treated as the standardized predictor in the toy simulation.
    We center Z globally for numerical stability.
    """
    Zc = Z - Z.mean(axis=0, keepdims=True)
    n, p = Zc.shape
    M = np.zeros((p, p))

    for cell in partition:
        mask = np.isin(Y, np.array(cell))
        count = int(mask.sum())

        if count == 0:
            continue

        p_h = count / n
        mean_h = Zc[mask, :].mean(axis=0)
        M += p_h * np.outer(mean_h, mean_h)

    return M


def top_eigenspace(M: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(M)
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    return vals[:d], vecs[:, :d]


def projection_matrix(B: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(B)
    return Q @ Q.T


def subspace_projection_error(B_hat: np.ndarray, B_true: np.ndarray) -> float:
    P_hat = projection_matrix(B_hat)
    P_true = projection_matrix(B_true)
    return float(np.linalg.norm(P_hat - P_true, ord="fro") ** 2)


def evaluate_sir_methods(
    Z: np.ndarray,
    Y: np.ndarray,
    B_true: np.ndarray,
    d: int,
    methods: Dict[str, List[List[int]]],
) -> pd.DataFrame:
    rows = []

    for method_name, partition in methods.items():
        M = sir_matrix_from_partition(Z, Y, partition)
        eigvals, eigvecs = top_eigenspace(M, d)
        err = subspace_projection_error(eigvecs, B_true)

        rows.append(
            {
                "method": method_name,
                "num_slices": len(partition),
                "projection_error": err,
                "top_eigenvalue": float(eigvals[0]) if len(eigvals) > 0 else np.nan,
                "eigenvalues": eigvals,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 6. Plot helpers
# ============================================================

def plot_bar_metric(df: pd.DataFrame, metric: str, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df["method"], df[metric])
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_hidden_signal(m: np.ndarray, B_true: np.ndarray, n_bits: int):
    b1 = B_true[:, 0]
    scores = m @ b1

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(len(scores)), scores, marker="o")
    ax.set_title("Hidden inverse regression signal: first true direction score")
    ax.set_xlabel("response state y")
    ax.set_ylabel(r"$b_1^\top m(y)$")
    ax.set_xticks(np.arange(len(scores)))
    ax.set_xticklabels([int_to_bin(y, n_bits) for y in range(len(scores))], rotation=90)
    fig.tight_layout()
    return fig


def plot_simon_histogram(zs: List[int], n: int, true_s: int):
    counts = pd.Series([int_to_bin(z, n) for z in zs]).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title(f"Simon measurement histogram: z · s = 0 mod 2, s={int_to_bin(true_s, n)}")
    ax.set_xlabel("measured z")
    ax.set_ylabel("count")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return fig


def plot_repeated_summary(df: pd.DataFrame):
    summary = (
        df.groupby("method")["projection_error"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("mean")
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["method"], summary["mean"], yerr=summary["std"].fillna(0.0))
    ax.set_title("Repeated simulation: mean projection error")
    ax.set_ylabel("mean ± sd")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()

    return fig, summary


# ============================================================
# 7. Streamlit app
# ============================================================

st.set_page_config(
    page_title="Quantum Group-SIR Demo",
    page_icon="🧩",
    layout="wide",
)

st.title("🧩 Quantum-Assisted Hidden Symmetry Discovery for Group-Action SIR")
st.caption(
    "SIR의 slice selection을 group action, orbit slicing, hidden stabilizer subgroup, "
    "그리고 Simon algorithm으로 연결하는 proof-of-concept 앱."
)

with st.sidebar:
    st.header("실험 설정")

    n_bits = st.slider(
        "binary factor 개수 n",
        min_value=3,
        max_value=5,
        value=4,
        step=1,
        help="response space Ω=(Z₂)^n 의 dimension입니다.",
    )

    all_nonzero_s = list(range(1, 2 ** n_bits))
    default_s = min(0b1010, 2 ** n_bits - 1)
    if default_s == 0:
        default_s = 1

    hidden_s = st.selectbox(
        "hidden symmetry s",
        options=all_nonzero_s,
        index=all_nonzero_s.index(default_s) if default_s in all_nonzero_s else 0,
        format_func=lambda x: f"{int_to_bin(x, n_bits)} (decimal {x})",
        help="m(y)=m(y⊕s)를 만족하는 hidden XOR symmetry입니다.",
    )

    p = st.slider("predictor dimension p", 3, 20, 6, 1)
    d = st.slider("structural dimension d", 1, min(3, p), 1, 1)
    sample_size = st.slider("sample size", 50, 3000, 500, 50)
    signal_strength = st.slider("signal strength", 0.1, 5.0, 1.5, 0.1)
    noise_sigma = st.slider("noise sigma", 0.0, 3.0, 0.8, 0.1)

    simon_shots = st.slider(
        "Simon shots",
        min_value=1,
        max_value=40,
        value=max(8, n_bits + 4),
        step=1,
        help="Simon measurement에서 얻는 equation z·s=0의 개수입니다.",
    )

    repetitions = st.slider("반복 simulation 횟수", 10, 300, 50, 10)
    seed = st.number_input("random seed", min_value=0, max_value=10_000_000, value=1234, step=1)

    st.divider()

    run_qiskit_check = st.checkbox(
        "Qiskit Statevector 확인 실행",
        value=False,
        help="Qiskit이 설치되어 있고 n이 작으면 실제 Simon circuit의 statevector distribution을 확인합니다.",
    )


tab_intro, tab_sir, tab_bridge, tab_hsp, tab_simon, tab_experiment, tab_repeated, tab_discussion = st.tabs(
    [
        "1. Motivation",
        "2. SIR background",
        "3. Why group action?",
        "4. HSP framework",
        "5. Simon demo",
        "6. Toy experiment",
        "7. Repeated simulation",
        "8. Discussion",
    ]
)


# ============================================================
# Tab 1. Motivation
# ============================================================

with tab_intro:
    st.header("1. Motivation: SIR에서 slice를 어떻게 정할 것인가?")

    md(
        """
        이 앱은 **Sliced Inverse Regression**, 줄여서 **SIR**, 의 slice selection 문제에서 출발한다.
        SIR은 고차원 predictor X와 response Y 사이의 관계를 설명하는 중요한 저차원 방향을 찾는 방법이다.
        하지만 실제로 SIR을 쓰려면 response Y를 여러 slice로 나누어야 한다.
        """
    )

    eq(r"\pi=\{A_1,\dots,A_H\}")

    md("여기서 문제가 생긴다.")

    eq(r"\text{slice 개수 }H\text{를 몇 개로 해야 하는가?}")
    eq(r"\text{어떤 response 값들을 같은 slice로 묶어야 하는가?}")

    md(
        """
        기존 SIR에서는 보통 H를 사람이 정하거나 cross-validation으로 고른다.
        하지만 response space 자체가 구조를 가진 경우에는 더 자연스러운 방법이 있다.
        예를 들어 response가 단순한 실수값이 아니라 binary experimental condition이라고 하자.
        """
    )

    eq(r"Y=(Y_1,Y_2,Y_3,Y_4)\in\{0,1\}^4")

    md(
        """
        여기서 각 coordinate는 temperature high/low, pressure high/low, catalyst on/off,
        cooling mode A/B 같은 실험 조건일 수 있다. 이 경우 response state들은 그냥 unordered label이 아니다.
        어떤 factor를 toggle하는 transformation이 있고, 여러 transformation을 합성할 수 있다.
        즉 response space에는 자연스럽게 group action이 있다.
        """
    )

    st.info(
        "핵심 질문: SIR의 slice를 사람이 임의로 자르지 말고, response space의 symmetry로 만들 수 없을까?"
    )

    st.success(
        "핵심 메시지: structured response에서는 slice selection이 tuning 문제가 아니라 hidden symmetry discovery 문제가 될 수 있다."
    )


# ============================================================
# Tab 2. SIR background
# ============================================================

with tab_sir:
    st.header("2. SIR background: inverse regression으로 중요한 방향 찾기")

    md(
        """
        먼저 SIR의 기본 아이디어를 정리하자. predictor가 고차원일 때,
        우리는 X 전체가 아니라 작은 dimension의 projection만으로 Y와의 관계를 설명하고 싶다.
        """
    )

    eq(r"X\in\mathbb R^p")
    eq(r"B^\top X\in\mathbb R^d,\qquad d\ll p")

    md(
        """
        여기서 B의 column space가 찾고 싶은 **dimension reduction subspace**다.
        SIR은 direct regression을 직접 추정하지 않고, 반대로 inverse regression을 본다.
        """
    )

    eq(r"E(Y\mid X)")
    eq(r"E(X\mid Y)")

    md("predictor를 표준화한 변수를 Z라고 하면, 핵심 object는 다음이다.")

    eq(r"m(y)=E(Z\mid Y=y)")

    md(
        """
        이것을 **inverse regression curve**라고 부른다. 직관적으로 m(y)는 response가 y일 때
        predictor가 평균적으로 어느 방향으로 움직이는지를 나타낸다. SIR matrix는 다음과 같다.
        """
    )

    eq(r"M=\operatorname{Cov}\{E(Z\mid Y)\}")

    md(
        """
        이 행렬의 leading eigenvectors가 중요한 dimension reduction directions를 준다.
        sample에서는 Y를 slice로 나누고 각 slice 안에서 평균을 낸다.
        """
    )

    eq(r"\widehat M_\pi=\sum_{A\in\pi}\widehat p_A\,\widehat m_A\widehat m_A^\top")

    st.info(
        "핵심: SIR은 slice별 평균 vector를 이용하므로, slice를 어떻게 만들지가 매우 중요하다."
    )

    st.subheader("기존 slice selection의 약점")

    md(
        """
        일반적인 SIR에서는 Y를 순서대로 자르거나, 미리 정한 개수 H개의 slice로 나눈다.
        그러나 이런 방식은 다음 한계를 가진다.

        - slice 개수 H가 임의적이다.
        - response 값들 사이의 구조나 symmetry를 쓰지 않는다.
        - 실제로 같은 inverse regression profile을 가진 response states를 따로따로 볼 수 있다.
        - slice가 너무 많으면 각 slice의 sample mean이 noisy해진다.
        - 잘못 묶으면 서로 다른 signal을 섞어 bias를 만들 수 있다.
        """
    )

    st.success(
        "다음 질문: 어떤 response states를 같은 slice로 묶어도 SIR information을 잃지 않는가?"
    )


# ============================================================
# Tab 3. Why group action?
# ============================================================

with tab_bridge:
    st.header("3. 왜 group action이 나오는가?")

    md("SIR에서 slice는 response values를 묶는 partition이다.")
    eq(r"\pi=\{A_1,\dots,A_H\}")

    md(
        """
        보통은 이 partition을 사람이 직접 정한다. 그러나 response space Ω가 구조를 가진다면,
        가능한 slicing을 더 원리적으로 만들 수 있다.
        """
    )

    st.info("핵심 아이디어: response values를 임의로 묶지 말고, group action의 orbit으로 묶자.")

    md("어떤 group G가 response space Ω에 작용한다고 하자.")
    eq(r"G\curvearrowright\Omega")

    md("즉 각 group element g는 response state ω를 다른 response state로 보낸다.")
    eq(r"\omega\mapsto g\omega")

    md(
        """
        subgroup L을 하나 잡으면, ω에서 출발해서 L의 원소들로 이동할 수 있는 모든 state들의 집합이 생긴다.
        이것을 L-orbit이라고 한다.
        """
    )

    eq(r"L\omega=\{\ell\omega:\ell\in L\}")

    md("orbit들은 response space를 자동으로 partition한다.")
    eq(r"\pi_L=\Omega/L")

    md(
        """
        따라서 subgroup L 하나를 고르면 slicing이 자동으로 생긴다.
        이것이 **orbit slicing**이다.
        """
    )

    st.subheader("Binary response space에서의 구체적 예시")

    md("이 앱에서는 response space를 다음으로 둔다.")
    eq(r"\Omega=(\mathbb Z_2)^n")

    md("각 response state는 binary factor 조합이다.")
    eq(r"y=(y_1,\dots,y_n)")

    md("이 공간에서 group operation은 XOR이고, group action도 XOR로 주어진다.")
    eq(r"g\cdot y=y\oplus g")

    md(
        """
        여기서 g는 어떤 factors를 toggle할지 나타낸다. 예를 들어 n=4이고 g=1010이면
        첫 번째 factor와 세 번째 factor를 동시에 toggle하는 transformation이다. 만약 subgroup이 다음과 같다면,
        """
    )

    eq(r"K=\{0000,1010\}")

    md("K-orbit은 다음과 같은 pair들이다.")
    eq(r"\{y,y\oplus 1010\}")

    st.subheader("왜 orbit으로 묶어도 되는가? Lossless slicing idea")

    md("이제 SIR의 inverse regression curve를 다시 보자.")
    eq(r"m(\omega)=E(Z\mid Y=\omega)")

    md("만약 어떤 subgroup L에 대해 다음이 성립한다면,")
    eq(r"m(\ell\omega)=m(\omega)\qquad \forall \ell\in L,\ \omega\in\Omega")

    md(
        """
        같은 L-orbit 안에 있는 response states는 같은 inverse regression profile을 가진다.
        그러면 그 response states를 하나의 slice로 묶어도 SIR이 보는 평균 profile은 변하지 않는다.
        population level에서는 다음 implication을 기대할 수 있다.
        """
    )

    eq(r"m\text{ is }L\text{-invariant}\quad\Longrightarrow\quad M_{\pi_L}=M")

    st.success(
        "해석: inverse regression curve를 보존하는 symmetry로 묶으면 SIR signal을 잃지 않는다."
    )

    st.info(
        "따라서 slice selection은 이제 단순히 H를 고르는 문제가 아니라, 어떤 subgroup이 inverse regression curve를 보존하는가의 문제가 된다."
    )

    st.subheader("현재 앱 설정에서의 orbit slicing")

    current_partition = pair_orbits_from_s(n_bits, hidden_s)
    st.write(f"현재 hidden symmetry: `{int_to_bin(hidden_s, n_bits)}`")
    st.dataframe(partition_to_dataframe(current_partition, n_bits), use_container_width=True)

    md(
        """
        위 표는 현재 hidden symmetry s가 주어졌을 때 생기는 orbit slicing이다.
        각 row가 하나의 slice이고, 같은 row 안의 response states는 다음 관계로 묶인다.
        """
    )

    eq(r"y\sim y\oplus s")


# ============================================================
# Tab 4. HSP framework
# ============================================================

with tab_hsp:
    st.header("4. Hidden stabilizer subgroup과 HSP framework")

    md(
        """
        앞 section의 결론은 다음이었다. 좋은 slicing을 찾으려면 inverse regression curve를 보존하는 subgroup을 찾아야 한다.
        이 subgroup을 stabilizer subgroup이라고 쓸 수 있다.
        """
    )

    eq(r"K_m=\operatorname{Stab}_G(m)=\{g\in G:m(g\omega)=m(\omega)\ \forall\omega\in\Omega\}")

    md(
        """
        즉 K_m은 inverse regression curve m을 바꾸지 않는 모든 group transformations의 집합이다.
        K_m을 알면 slicing은 자동으로 결정된다.
        """
    )

    eq(r"\pi_{K_m}=\Omega/K_m")

    compare_df = pd.DataFrame(
        {
            "관점": ["선택 대상", "slice 생성 방식", "핵심 질문", "이상적 target"],
            "기존 SIR": ["slice 개수 H", "사람이 임의로 자름", "몇 개로 자를까?", "좋은 partition"],
            "Group-action SIR": [
                "subgroup L ≤ G",
                "subgroup orbit으로 자름",
                "어떤 symmetry를 보존할까?",
                "stabilizer subgroup K_m",
            ],
        }
    )

    st.dataframe(compare_df, use_container_width=True)

    st.success("중심 문장: SIR slice selection을 hidden stabilizer subgroup discovery로 바꾼다.")

    st.subheader("Hidden Subgroup Problem과의 연결")

    md(
        """
        Quantum algorithm 쪽에는 **Hidden Subgroup Problem**, 줄여서 **HSP**, 이라는 중요한 problem class가 있다.
        일반적인 HSP는 다음과 같이 쓴다. finite group G와 함수 f가 있고,
        """
    )

    eq(r"f:G\to S")

    md("어떤 hidden subgroup K가 있어서 다음을 만족한다고 하자.")
    eq(r"f(g)=f(g')\quad\Longleftrightarrow\quad gK=g'K")

    md(
        """
        즉 f는 같은 coset 위에서는 같은 값을 가지고, 서로 다른 coset에서는 다른 값을 가진다.
        목표는 oracle access to f를 이용해 hidden subgroup K를 찾는 것이다.
        Group-action SIR에서는 이 구조가 다음과 비슷하게 나타난다.
        """
    )

    eq(r"f\quad\leftrightarrow\quad m")
    eq(r"K\quad\leftrightarrow\quad K_m=\operatorname{Stab}_G(m)")
    eq(r"\text{coset/orbit structure}\quad\leftrightarrow\quad\text{SIR slice structure}")

    md("즉 hidden subgroup을 찾는 것은 곧 SIR에서 어떤 orbit slicing을 써야 하는지 찾는 것과 연결된다.")

    st.warning(
        "중요한 제한: 이 앱은 general finite-group HSP를 푸는 앱이 아니다. "
        "일반 HSP는 넓고 어려운 문제다. 여기서는 HSP framework를 큰 그림으로 제시하고, "
        "수업에서 다룬 Simon algorithm이 정확히 적용되는 특수 case를 구현한다."
    )

    st.subheader("왜 Simon algorithm case로 제한하는가?")

    md(
        """
        Simon algorithm은 HSP의 가장 대표적인 abelian special case 중 하나다.
        group은 다음과 같다.
        """
    )

    eq(r"G=(\mathbb Z_2)^n")

    md("hidden subgroup은 다음 꼴이다.")
    eq(r"K=\{0,s\}")

    md("이때 함수는 다음을 만족한다.")
    eq(r"f(x)=f(x\oplus s)")

    md("이 구조는 이 앱의 Group-action SIR toy model과 정확히 맞는다.")
    eq(r"m(y)=m(y\oplus s)")
    eq(r"K_m=\{0,s\}")
    eq(r"\{y,y\oplus s\}")

    md(
        """
        따라서 Simon algorithm은 단순한 quantum algorithm demo가 아니라,
        이 프로젝트에서 hidden symmetry를 찾아 SIR slice를 결정하는 역할을 한다.
        """
    )

    st.info(
        "정리: general HSP는 큰 이론적 프레임이고, Simon algorithm은 이 프레임 안에서 실제 앱으로 구현 가능한 proof-of-concept다."
    )


# ============================================================
# Tab 5. Simon demo
# ============================================================

with tab_simon:
    st.header("5. Simon algorithm demo: hidden XOR symmetry 찾기")

    md(
        """
        Simon problem은 hidden string s가 있고, quantum oracle을 이용해 s를 찾는 문제다.
        핵심 구조는 다음이다.
        """
    )

    eq(r"f(x)=f(x\oplus s)")

    md("Simon algorithm은 측정할 때마다 다음을 만족하는 vector z를 준다.")
    eq(r"z\cdot s=0\pmod 2")

    md(
        """
        여러 개의 z를 모으면 s에 대한 선형방정식들이 생기고,
        Gaussian elimination over F_2로 s를 복원할 수 있다.
        이 앱에서는 두 층을 구분한다.

        - Quantum layer: Simon algorithm이 hidden s를 찾는다.
        - Statistical layer: 찾은 s로 orbit slicing을 만들고 SIR을 실행한다.
        """
    )

    simon_rng = np.random.default_rng(int(seed) + 100)
    zs = sample_simon_measurements(n_bits, hidden_s, simon_shots, simon_rng)
    rec = recover_s_from_zs(n_bits, zs)

    meas_df = pd.DataFrame(
        {
            "shot": np.arange(1, len(zs) + 1),
            "z_decimal": zs,
            "z_binary": [int_to_bin(z, n_bits) for z in zs],
            "z_dot_true_s_mod2": [dot_mod2_int(z, hidden_s) for z in zs],
        }
    )

    col1, col2 = st.columns([1.1, 1.0])

    with col1:
        st.subheader("Simon measurements")
        st.dataframe(meas_df, use_container_width=True)

    with col2:
        st.subheader("복원 결과")
        st.metric("rank of equations", rec["rank"])
        st.metric("nullity", rec["nullity"])

        if rec["est_s"] is not None:
            st.success(f"unique recovery: ŝ = {int_to_bin(rec['est_s'], n_bits)}")
            st.write(f"true s = `{int_to_bin(hidden_s, n_bits)}`")
            st.write(f"success = `{rec['est_s'] == hidden_s}`")
        else:
            st.warning("equation이 아직 부족해서 hidden s가 unique하게 복원되지 않았습니다.")
            basis_str = [int_to_bin(x, n_bits) for x in rec["basis_ints"]]
            st.write("nullspace basis:", basis_str)

    st.pyplot(plot_simon_histogram(zs, n_bits, hidden_s))

    st.subheader("Qiskit Statevector check")

    if run_qiskit_check:
        if not qiskit_available():
            st.error("현재 환경에 Qiskit이 설치되어 있지 않습니다. `pip install qiskit` 후 다시 실행하세요.")
        elif n_bits > 4:
            st.warning("explicit unitary oracle이 커지므로 Qiskit check는 n≤4에서만 실행하는 것을 권장합니다.")
        else:
            with st.spinner("Qiskit Statevector simulation 실행 중..."):
                qc, input_probs, err = try_qiskit_distribution(n_bits, hidden_s)

            if err is not None:
                st.error(f"Qiskit 실행 중 오류: {err}")
            else:
                st.code(str(qc.draw(output="text")), language="text")

                q_probs_df = pd.DataFrame(
                    {
                        "z": [int_to_bin(z, n_bits) for z in range(2 ** n_bits)],
                        "probability": input_probs,
                        "z_dot_s": [dot_mod2_int(z, hidden_s) for z in range(2 ** n_bits)],
                    }
                )

                st.dataframe(q_probs_df, use_container_width=True)

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(q_probs_df["z"], q_probs_df["probability"])
                ax.set_title("Qiskit Statevector input-register distribution")
                ax.set_xlabel("z")
                ax.set_ylabel("probability")
                ax.tick_params(axis="x", rotation=90)
                fig.tight_layout()
                st.pyplot(fig)

                st.caption(
                    "Simon algorithm의 이상적 결과는 z·s=0을 만족하는 z에만 probability mass가 놓이는 것입니다."
                )
    else:
        st.info("Sidebar에서 `Qiskit Statevector 확인 실행`을 체크하면 실제 circuit distribution을 확인합니다.")


# ============================================================
# Tab 6. Toy experiment
# ============================================================

with tab_experiment:
    st.header("6. Toy experiment: orbit slicing이 SIR 성능에 미치는 영향")

    md(
        """
        이제 이론적 연결을 실제 toy data에서 확인한다.
        데이터는 다음 구조로 생성된다.
        """
    )

    eq(r"Y_i\sim \operatorname{Unif}((\mathbb Z_2)^n)")
    eq(r"Z_i=m(Y_i)+\varepsilon_i,\qquad \varepsilon_i\sim N(0,\sigma^2 I_p)")

    md("hidden symmetry s에 대해 다음이 성립하도록 만든다.")
    eq(r"m(y)=m(y\oplus s)")

    md("즉 진짜 stabilizer subgroup은 다음이다.")
    eq(r"K_m=\{0,s\}")

    md("이상적인 orbit slicing은 다음 pair들이다.")
    eq(r"\{y,y\oplus s\}")

    md(
        """
        우리는 다섯 가지 slicing 방법을 비교한다.

        1. Full slicing: 모든 response state를 따로 slice로 둔다.
        2. Random pair slicing: response state를 무작위 pair로 묶는다.
        3. Wrong symmetry slicing: 틀린 symmetry로 orbit slicing을 만든다.
        4. Oracle symmetry slicing: 진짜 hidden s를 알고 있다고 가정한다.
        5. Simon-recovered slicing: Simon algorithm으로 estimated s를 찾고 orbit slicing을 만든다.

        성능은 true subspace와 estimated subspace의 projection distance로 측정한다.
        """
    )

    eq(r"\|\widehat P-P\|_F^2")

    md("값이 작을수록 진짜 dimension reduction direction을 잘 찾은 것이다.")

    exp_rng = np.random.default_rng(int(seed) + 200)

    data = generate_toy_inverse_regression_data(
        n_bits=n_bits,
        p=p,
        d=d,
        hidden_s=hidden_s,
        sample_size=sample_size,
        signal_strength=signal_strength,
        noise_sigma=noise_sigma,
        rng=exp_rng,
    )

    Y = data["Y"]
    Z = data["Z"]
    m = data["m"]
    B_true = data["B_true"]

    zs_exp = sample_simon_measurements(n_bits, hidden_s, simon_shots, exp_rng)
    rec_exp = recover_s_from_zs(n_bits, zs_exp)
    est_s = rec_exp["est_s"]
    wrong_s = make_wrong_s(n_bits, hidden_s, exp_rng)

    methods = {
        "Full slicing": full_partition(n_bits),
        "Random pair slicing": random_pair_partition(n_bits, exp_rng),
        "Wrong symmetry slicing": pair_orbits_from_s(n_bits, wrong_s),
        "Oracle symmetry slicing": pair_orbits_from_s(n_bits, hidden_s),
    }

    if est_s is not None:
        methods["Simon-recovered slicing"] = pair_orbits_from_s(n_bits, est_s)
    else:
        methods["Simon fallback: full slicing"] = full_partition(n_bits)

    result_df = evaluate_sir_methods(Z, Y, B_true, d, methods)
    result_df_display = result_df.drop(columns=["eigenvalues"]).sort_values("projection_error")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Single-run settings")
        st.write(f"true hidden s: `{int_to_bin(hidden_s, n_bits)}`")
        st.write(f"wrong symmetry baseline s_wrong: `{int_to_bin(wrong_s, n_bits)}`")

        if est_s is not None:
            st.write(f"Simon recovered ŝ: `{int_to_bin(est_s, n_bits)}`")
            st.write(f"Simon success: `{est_s == hidden_s}`")
        else:
            st.write("Simon recovered ŝ: `ambiguous`")
            st.write("Simon success: `False`")

        st.dataframe(result_df_display, use_container_width=True)

    with col2:
        st.pyplot(plot_hidden_signal(m, B_true, n_bits))
        st.pyplot(
            plot_bar_metric(
                result_df_display,
                metric="projection_error",
                title="Single-run SIR subspace recovery error",
            )
        )

    st.subheader("해석")

    md(
        """
        이 실험에서 중요한 비교는 Random pair slicing과 Oracle / Simon-recovered slicing이다.
        둘 다 response states를 pair로 묶을 수 있지만, 차이는 크다.

        - Random pair slicing은 group symmetry와 무관하게 묶는다.
        - Oracle slicing은 진짜 stabilizer subgroup의 orbit으로 묶는다.
        - Simon-recovered slicing은 quantum algorithm이 찾은 hidden symmetry의 orbit으로 묶는다.
        """
    )

    st.success(
        "핵심 메시지: 좋은 slice는 단순히 적당한 크기의 묶음이 아니라, inverse regression symmetry를 보존하는 orbit이다."
    )


# ============================================================
# Tab 7. Repeated simulation
# ============================================================

with tab_repeated:
    st.header("7. Repeated simulation")

    md(
        """
        반복 simulation에서는 매번 새 toy data를 만들고, 같은 방법들을 비교한다.
        이 결과는 noise level, sample size, Simon shots가 성능에 어떤 영향을 주는지 보여준다.
        특히 다음 현상을 확인할 수 있다.

        - noise가 크면 모든 SIR 방법의 subspace recovery가 어려워진다.
        - sample size가 작으면 full slicing은 각 slice 평균이 불안정해질 수 있다.
        - hidden symmetry를 찾으면 orbit slicing으로 sample을 pooling하여 variance를 줄일 수 있다.
        - Simon shots가 부족하면 s 복원이 ambiguous할 수 있다.
        """
    )

    run_repeated = st.button("반복 simulation 실행", type="primary")

    if run_repeated:
        rows = []
        success_count = 0
        ambiguous_count = 0
        progress = st.progress(0)
        base_rng = np.random.default_rng(int(seed) + 999)

        for r in range(repetitions):
            rep_rng = np.random.default_rng(int(base_rng.integers(0, 10_000_000)))

            data_r = generate_toy_inverse_regression_data(
                n_bits=n_bits,
                p=p,
                d=d,
                hidden_s=hidden_s,
                sample_size=sample_size,
                signal_strength=signal_strength,
                noise_sigma=noise_sigma,
                rng=rep_rng,
            )

            Y_r = data_r["Y"]
            Z_r = data_r["Z"]
            B_true_r = data_r["B_true"]

            zs_r = sample_simon_measurements(n_bits, hidden_s, simon_shots, rep_rng)
            rec_r = recover_s_from_zs(n_bits, zs_r)
            est_s_r = rec_r["est_s"]

            if est_s_r is None:
                ambiguous_count += 1
            elif est_s_r == hidden_s:
                success_count += 1

            wrong_s_r = make_wrong_s(n_bits, hidden_s, rep_rng)

            methods_r = {
                "Full slicing": full_partition(n_bits),
                "Random pair slicing": random_pair_partition(n_bits, rep_rng),
                "Wrong symmetry slicing": pair_orbits_from_s(n_bits, wrong_s_r),
                "Oracle symmetry slicing": pair_orbits_from_s(n_bits, hidden_s),
            }

            if est_s_r is not None:
                methods_r["Simon-recovered slicing"] = pair_orbits_from_s(n_bits, est_s_r)
            else:
                methods_r["Simon fallback: full slicing"] = full_partition(n_bits)

            df_r = evaluate_sir_methods(Z_r, Y_r, B_true_r, d, methods_r)
            df_r["rep"] = r
            df_r["simon_status"] = rec_r["status"]
            df_r["simon_success"] = (est_s_r == hidden_s) if est_s_r is not None else False
            rows.append(df_r)

            progress.progress((r + 1) / repetitions)

        all_results = pd.concat(rows, ignore_index=True)
        fig, summary = plot_repeated_summary(all_results)

        st.subheader("Simon recovery summary")
        st.metric("Simon exact success count", f"{success_count} / {repetitions}")
        st.metric("Simon exact success rate", f"{success_count / repetitions:.3f}")
        st.metric("Ambiguous recovery count", f"{ambiguous_count} / {repetitions}")

        st.subheader("Projection error summary")
        st.dataframe(summary, use_container_width=True)
        st.pyplot(fig)

        st.subheader("Raw repeated results")
        st.dataframe(
            all_results.drop(columns=["eigenvalues"]),
            use_container_width=True,
        )

        st.download_button(
            label="simulation 결과 CSV 다운로드",
            data=all_results.drop(columns=["eigenvalues"]).to_csv(index=False).encode("utf-8"),
            file_name="group_sir_repeated_simulation.csv",
            mime="text/csv",
        )
    else:
        st.info("버튼을 누르면 현재 sidebar 설정으로 repeated simulation을 실행합니다.")


# ============================================================
# Tab 8. Discussion
# ============================================================

with tab_discussion:
    st.header("8. Discussion: 무엇을 보여준 것인가?")

    st.subheader("전체 구조")

    md("이 프로젝트의 전체 구조는 다음과 같다.")

    eq(
        r"\mathrm{SIR\ slice\ selection}"
        r"\Longrightarrow"
        r"\mathrm{group\ action\ orbit\ slicing}"
        r"\Longrightarrow"
        r"\mathrm{hidden\ stabilizer\ subgroup\ discovery}"
        r"\Longrightarrow"
        r"\mathrm{Simon\ algorithm\ proof\ of\ concept}"
    )

    md("기존 SIR에서는 slice 개수 H를 직접 고른다.")
    eq(r"H=4,\ 8,\ 16,\dots")

    md(
        """
        하지만 group-structured response에서는 slice 개수보다 더 근본적인 질문이 있다.
        어떤 response states가 같은 inverse regression information을 가지는가?
        이 질문은 stabilizer subgroup으로 표현된다.
        """
    )

    eq(r"K_m=\{g\in G:m(g\omega)=m(\omega)\ \forall\omega\}")

    md("K_m을 알면 orbit slicing이 자동으로 생긴다.")
    eq(r"\Omega/K_m")

    st.subheader("왜 현실 데이터에 의미가 있는가?")

    md(
        """
        이 방법은 모든 response에 적용되는 general-purpose SIR이 아니다.
        대신 response space 자체가 구조를 가진 경우에 적합하다.
        예를 들어:

        - manufacturing process의 binary factor 조합
        - treatment on/off 조합
        - gene mutation pattern
        - experimental design setting
        - multi-condition sensor experiment

        이런 데이터에서는 response state가 자연스럽게 binary group structure를 가진다.
        """
    )

    eq(r"(\mathbb Z_2)^n")

    md(
        """
        어떤 factor 조합을 동시에 toggle해도 평균 predictor profile이 변하지 않는다면,
        그것은 hidden symmetry다. 이 symmetry를 찾으면 같은 정보를 가진 response conditions를 하나의 slice로 묶을 수 있다.
        그 결과 slice별 sample size가 증가하고, noisy한 sample mean이 안정화되며,
        SIR의 estimated direction이 더 안정될 수 있다.
        """
    )

    st.subheader("Quantum advantage를 어떻게 이해해야 하는가?")

    md(
        """
        이 앱은 현실 데이터에서 즉시 practical speedup을 보인다는 주장을 하지 않는다.
        실제 statistical data에서는 m(y)를 정확히 아는 oracle이 아니라 sample estimate만 있기 때문이다.
        대신 이 프로젝트는 다음 점을 보여준다.
        """
    )

    st.info("Group-action SIR의 subgroup selection은 Hidden Subgroup Problem처럼 해석될 수 있다.")

    md(
        """
        그리고 binary group case에서는 이 문제가 Simon problem으로 떨어진다.
        Simon algorithm은 ideal oracle setting에서 hidden XOR symmetry를 quantum query로 효율적으로 찾는다.
        즉 quantum algorithm은 단순히 장식으로 붙은 것이 아니라,
        hidden symmetry discovery라는 Group-SIR의 핵심 단계에 들어간다.
        """
    )

    st.subheader("Limitations")

    md(
        """
        정직하게 말하면 이 proof-of-concept에는 중요한 한계가 있다.

        1. 모든 response space에 group action이 있는 것은 아니다.
        2. Simon algorithm은 binary group의 hidden XOR symmetry에 특화되어 있다.
        3. 실제 데이터에서는 m(y)를 정확히 query할 수 없고, sample로 m-hat(y)를 추정해야 한다.
        4. general finite-group HSP는 넓고 어려운 문제이며, 이 앱은 general HSP solver가 아니다.
        5. 따라서 이 앱은 complete statistical method가 아니라, quantum-assisted Group-SIR의 conceptual demonstration이다.

        그럼에도 이 구조는 강한 메시지를 가진다.
        """
    )

    st.success(
        "Structured response에서는 slice selection이 tuning이 아니라 symmetry discovery가 될 수 있다."
    )

    st.success(
        "최종 메시지: Simon algorithm이 찾은 hidden symmetry가 SIR의 orbit slicing을 결정한다. "
        "즉 quantum algorithm의 output이 통계적 dimension reduction procedure의 structural input이 된다."
    )
