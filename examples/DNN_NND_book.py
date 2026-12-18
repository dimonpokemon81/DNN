"""
Neural Network Design (Hagan, Demuth, Beale) — Progressive Examples Suite
=========================================================================

Educational examples built with the custom `DNN` framework, progressing from
simple single-neuron perceptrons (Chapter 3) to complex multi-branch recurrent
and tapped-delay dynamic neural networks (Chapter 14).

Reference Textbook:
    Martin T. Hagan, Howard B. Demuth, Mark H. Beale, Orlando De Jesús,
    *Neural Network Design* (2nd Edition).

Curriculum & Example Index:
    - ex_01_apple_orange()              [Ch. 3]  Single-neuron perceptron (hardlims)
                                                 classifying Apple vs. Orange.
    - ex_02_hamming_network()           [Ch. 3]  Two-layer competitive Hamming network
                                                 with lateral inhibition (poslin).
    - ex_03_hopfield_network()          [Ch. 3]  Recurrent Hopfield associative memory
                                                 recovering prototype attractors (satlins).
    - ex_04_perceptron_logic_gates()    [Ch. 4]  Multi-neuron single-layer perceptron
                                                 computing AND, OR, and NAND gates.
    - ex_05_multilayer_xor()            [Ch. 11] Two-layer (2-2-1) network solving the
                                                 non-linearly separable XOR problem.
    - ex_06_function_approximation()    [Ch. 11] 1-5-1 MLP approximating multi-cycle
                                                 sinusoid (Figure 11.11 / nnd11fa).
    - ex_07_adaline_noise_cancellation()[Ch. 10] ADALINE with Tapped Delay Line (TDL)
                                                 for 60 Hz adaptive noise cancellation
                                                 trained via Steepest Descent (TA.SGD.BGD).
    - ex_08_bayesian_regularization()   [Ch. 13] Oversized 1-10-1 network on noisy data
                                                 regularized via TA.NO.BR (nnd13br).
    - ex_09_ftdnn_nonlinear_system_id() [Ch. 14] Focused Time-Delay Neural Network (FTDNN)
                                                 for nonlinear system identification.
    - ex_10_elman_recurrent_sequence()  [Ch. 14] Layer-Recurrent (Elman) network with
                                                 hidden state feedback tracking impulse decay.
    - ex_11_narx_nonlinear_autoregressive()[Ch. 14] Closed-loop NARX network with output-to-
                                                 hidden feedback for dynamic plant modeling.
    - ex_12_hagan_p14_2_network()       [Ch. 14] 10-layer multi-branch dynamic benchmark
                                                 (Figure P14.2 / Problem P14.1) verifying
                                                 RTRL dynamic sensitivity sets (X, U).
    - ex_13_dtdnn_distributed_delay()   [Ch. 14] Distributed Time-Delay Network (DTDNN)
                                                 with multi-layer tapped delay lines.
    - ex_14_mimo_coupled_dynamic_system()[Ch. 14] Multi-Input / Multi-Output (MIMO) recurrent
                                                 network modeling a coupled dynamic plant.
    - ex_15_nonlinear_plant_reference_control()[Ch. 14-15] Closed-loop Model Reference
                                                 Adaptive Control (MRAC) cascaded with an
                                                 identified dynamic plant model.
    - ex_16_pattern_recognition_digits()[Ch. 11/13] 25-12-4 pattern classifier with
                                                 70/15/15 split, RBP early stopping,
                                                 confusionGraph, and patternGraph.
    - ex_17_chaotic_time_series_forecasting() [Ch. 14] Mackey-Glass chaotic time-series
                                                 6-step forecasting with sparse TDL
                                                 [0, 6, 12, 18] and BFGS (TA.NO.QN).
    - ex_18_inverse_plant_control()  [Ch. 14-15] Direct inverse dynamic plant control
                                                 tracking an unseen reference curve.
    - ex_19_series_parallel_to_parallel_narx() [Ch. 14] Two-phase Series-Parallel (open-loop)
                                                 training followed by weight transfer to
                                                 Closed-Loop Parallel NARX deployment.
    - ex_20_neural_state_observer()     [Ch. 14-15] Recurrent Luenberger-style neural observer
                                                 estimating unmeasured velocity state x2(k).
    - ex_21_neural_model_predictive_control() [Ch. 15] Receding-horizon Neural Model Predictive
                                                 Control (NN-MPC) with multi-step rollout.
    - ex_22_adaptive_critic_value_iteration() [Ch. 15] Heuristic Dynamic Programming (HDP)
                                                 Adaptive Critic learning Bellman cost-to-go.



Usage:
    Run any individual example function directly or execute the module:
        $ python DNN_NND_book_exp.py [1|2 ... | all]
"""

import numpy as np
from DNN import DNN, TF, TA
import sys


def ex_01_apple_orange():
    """
    Chapter 3: Perceptron Architecture — Apple vs. Orange Recognition.

    Classic example from Hagan et al., 'Neural Network Design'.
    A single-neuron perceptron classifies fruits based on 3 sensor inputs:
      1. Shape:   1 (round),  -1 (elliptical)
      2. Texture: 1 (smooth), -1 (rough)
      3. Weight:  1 (> 1 lb), -1 (< 1 lb)
    """
    print("\n=== Example 01: Apple vs. Orange Recognition (Hagan, Ch. 3) ===")

    # 1. Prototype input vectors (Q=2 samples, R=3 features)
    P = [
        [1, -1, -1],  # Prototype 1: Orange (round, rough, light)
        [1,  1, -1]   # Prototype 2: Apple  (round, smooth, light)
    ]

    # 2. Target outputs for symmetric hard-limit transfer function (hardlims)
    #   -1 -> Orange
    #    1 -> Apple
    T = [
        [-1],
        [1]
    ]

    # 3. Analytical weights and bias from the textbook decision boundary:
    # W * p + b = 0  =>  [0, 1, 0] * p + 0 = 0 (separates along the texture axis)
    W_init = np.array([[0.0, 1.0, 0.0]], dtype=DNN.M_DTYPE)
    b_init = np.array([[0.0]], dtype=DNN.M_DTYPE)

    # 4. Build the network
    dnn = DNN(
        inputs=[
            DNN.IN('sensor', P)
        ],
        layers=[
            DNN.LAY(
                id='perceptron',
                cnn=[DNN.LW('sensor', W=W_init)],
                b=b_init,
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.hardlims
            )
        ]
    )

    # Display network architecture summary
    dnn.print('more')
    dnn.view()

    # 5. Simulate on known prototypes
    print("\n--- Simulating Prototype Samples ---")
    dnn.sim(prnt='more')

    # 6. Test generalization on unseen fruit samples
    print("\n--- Testing Unseen Samples ---")
    test_samples = np.array([
        [-1,  1,  1],  # Elliptical, smooth, heavy -> Expected: Apple (1)
        [-1, -1,  1]   # Elliptical, rough, heavy  -> Expected: Orange (-1)
    ], dtype=DNN.M_DTYPE)

    outputs = dnn.sim(test_samples, prnt='more', ret='full')[0]

    for sample, out in zip(test_samples, outputs):
        pred_val = int(out[0, 0])
        fruit = "Apple" if pred_val == 1 else "Orange"
        print(
            f"Input: {sample.astype(int).tolist()} -> Output: {pred_val:2d} ({fruit})")


def ex_02_hamming_network():
    """
    Chapter 3: Hamming Network — Competitive Apple vs. Orange Recognition.

    Demonstrates a two-layer dynamic network with recurrent feedback:
      1. Feedforward Layer (purelin): Computes inner-product matching scores
         against stored prototype vectors (Orange & Apple).
      2. Recurrent Competitive Layer (poslin): Iteratively suppresses the weaker
         neuron via lateral inhibition (delay=1) until only the winning class
         remains non-zero.
    """
    print("\n=== Example 02: Hamming Network (Hagan, Ch. 3) ===")

    # Prototype vectors (rows of W1):
    #   p1 (Orange) = [1, -1, -1]
    #   p2 (Apple)  = [1,  1, -1]
    # R = 3 inputs, S = 2 prototype neurons
    W1 = np.array([
        [1.0, -1.0, -1.0],
        [1.0,  1.0, -1.0]
    ], dtype=DNN.M_DTYPE)

    # Bias b1 = R = 3 (shifts inner products into [0, 2R] range)
    b1 = np.array([[3.0], [3.0]], dtype=DNN.M_DTYPE)

    # Recurrent Layer weights W2:
    # Diagonal = 1 (self-excitation), Off-diagonal = -epsilon (0 < eps < 1/(S-1))
    # With S = 2, eps = 0.5 -> W2 = [[1.0, -0.5], [-0.5, 1.0]]
    W2 = np.array([
        [1.0, -0.5],
        [-0.5,  1.0]
    ], dtype=DNN.M_DTYPE)

    # Present a noisy/ambiguous test fruit repeatedly across Q=5 time steps
    # so the recurrent competitive layer can converge to a winner:
    # Input: [-1, -1, -1] (elliptical, rough, light -> closer to Orange)
    steps = 5
    test_seq = np.tile(np.array([[-1.0, -1.0, -1.0]],
                                dtype=DNN.M_DTYPE), (steps, 1))

    dnn = DNN(
        inputs=[
            DNN.IN('sensor', test_seq)
        ],
        layers=[
            # Layer 1: Feedforward prototype matching
            DNN.LAY(
                id='feedforward',
                cnn=[DNN.LW('sensor', delay=0, W=W1)],
                b=b1,
                neuronN=2,
                tf=TF.purelin
            ),
            # Layer 2: Recurrent competitive layer (poslin = ReLU)
            # Note: In Hagan's Hamming net, a2(0) = a1(0). Here, feeding 'feedforward'
            # with delay=0 at step k=0 initializes the competition, and recurrent
            # feedback (delay=1) drives the loser to 0 over subsequent steps.
            DNN.LAY(
                id='recurrent',
                cnn=[
                    DNN.LW('feedforward', delay=0,
                           W=np.eye(2, dtype=DNN.M_DTYPE)),
                    DNN.LW('recurrent', delay=1, W=W2)
                ],
                b='no',
                neuronN=2,
                isOut=True,
                tf=TF.poslin
            )
        ]
    )

    dnn.print('more')
    dnn.view()

    # Simulate across all 5 time steps and inspect the convergence trajectory
    print("\n--- Simulating Competitive Convergence (5 Steps) ---")
    outputs = dnn.sim(prnt='more', ret='full')[0]

    winner_idx = int(np.argmax(outputs[-1]))
    winner_name = "Orange" if winner_idx == 0 else "Apple"
    print(f"\nConverged Winner (Neuron {winner_idx + 1}): {winner_name}")


def ex_03_hopfield_network():
    """
    Chapter 3: Hopfield Network — Associative Memory for Apple vs. Orange.

    A single-layer recurrent dynamic network with symmetric hard-limit feedback
    (satlins) and a unit delay (delay=1). Starting from a noisy or partial
    input vector p(0), the network iteratively updates its state:
        a(t) = satlins(W * a(t-1) + b)
    until it settles into one of the two stored prototype attractors:
        - Orange: [ 1, -1, -1]
        - Apple:  [ 1,  1, -1]
    """
    print("\n=== Example 03: Hopfield Network (Hagan, Ch. 3) ===")

    # Textbook recurrent weight matrix W and bias b (Hagan, Ch. 3)
    # Designed so [1, -1, -1] (Orange) and [1, 1, -1] (Apple) are stable fixed points
    W = np.array([
        [0.2,  0.0,  0.0],
        [0.0,  1.2,  0.0],
        [0.0,  0.0,  0.2]
    ], dtype=DNN.M_DTYPE)

    b = np.array([
        [0.9],
        [0.0],
        [-0.9]
    ], dtype=DNN.M_DTYPE)

    # Initial condition p(0) fed once at step k=0 (subsequent steps have 0 external input):
    # Test input: [-1, -1, -1] (wrong shape, rough texture, light weight -> Orange)
    steps = 5
    init_pulse = np.zeros((steps, 3), dtype=DNN.M_DTYPE)
    init_pulse[0] = [-1.0, -1.0, -1.0]

    dnn = DNN(
        inputs=[
            DNN.IN('init-state', init_pulse)
        ],
        layers=[
            DNN.LAY(
                id='hopfield',
                cnn=[
                    DNN.LW('init-state', delay=0,
                           W=np.eye(3, dtype=DNN.M_DTYPE)),
                    DNN.LW('hopfield', delay=1, W=W)
                ],
                b=b,
                neuronN=3,
                isOut=True,
                tf=TF.satlins
            )
        ]
    )

    dnn.print('more')
    dnn.view()

    print("\n--- Simulating State Trajectory (5 Steps) ---")
    trajectory = dnn.sim(prnt='more', ret='full')[0]

    final_state = np.round(trajectory[-1].flatten()).astype(int).tolist()
    if final_state == [1, -1, -1]:
        label = "Orange [1, -1, -1]"
    elif final_state == [1, 1, -1]:
        label = "Apple [1, 1, -1]"
    else:
        label = f"Unknown ({final_state})"

    print(f"\nRecovered Prototype: {label}")


def ex_04_perceptron_logic_gates():
    """
    Chapter 4: Perceptron Architecture — Logic Gates (AND, OR, NAND).

    Demonstrates a multi-neuron single-layer perceptron (R=2 inputs, S=3 neurons)
    computing three linearly separable Boolean functions in parallel using
    hardlim (0 / 1) transfer functions:
      - Neuron 1: AND  (w = [ 1.0,  1.0], b = -1.5)
      - Neuron 2: OR   (w = [ 1.0,  1.0], b = -0.5)
      - Neuron 3: NAND (w = [-1.0, -1.0], b =  1.5)
    """
    print("\n=== Example 04: Perceptron Logic Gates (Hagan, Ch. 4) ===")

    # All 4 binary input combinations (Q=4 samples, R=2 features)
    P = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ], dtype=DNN.M_DTYPE)

    # Target truth table: [AND, OR, NAND] for each input pair (Q=4, neuronN=3)
    T = np.array([
        [0.0, 0.0, 1.0],  # (0, 0) -> AND=0, OR=0, NAND=1
        [0.0, 1.0, 1.0],  # (0, 1) -> AND=0, OR=1, NAND=1
        [0.0, 1.0, 1.0],  # (1, 0) -> AND=0, OR=1, NAND=1
        [1.0, 1.0, 0.0]   # (1, 1) -> AND=1, OR=1, NAND=0
    ], dtype=DNN.M_DTYPE)

    # Weight matrix W (S=3 neurons x R=2 inputs) and bias vector b (S=3 x 1)
    W = np.array([
        [1.0,  1.0],   # Neuron 1: AND
        [1.0,  1.0],   # Neuron 2: OR
        [-1.0, -1.0]    # Neuron 3: NAND
    ], dtype=DNN.M_DTYPE)

    b = np.array([
        [-1.5],
        [-0.5],
        [1.5]
    ], dtype=DNN.M_DTYPE)

    dnn = DNN(
        inputs=[DNN.IN('logic-in', P)],
        layers=[
            DNN.LAY(
                id='gates',
                cnn=[DNN.LW('logic-in', W=W)],
                b=b,
                neuronN=3,
                target=DNN.TRG(T),
                tf=TF.hardlim
            )
        ]
    )

    dnn.print('more')
    dnn.view()

    print("\n--- Truth Table Verification ---")
    outputs = dnn.sim(prnt='', ret='full')[0]

    print("  p1  p2 | AND  OR  NAND")
    print("  -------+--------------")
    for inp, out in zip(P, outputs):
        p1, p2 = inp.astype(int)
        and_out, or_out, nand_out = out.flatten().astype(int)
        print(f"   {p1}   {p2} |  {and_out}    {or_out}    {nand_out}")


def ex_05_multilayer_xor():
    """
    Chapter 11: Multilayer Perceptron — Solving the XOR Problem.

    A single-layer perceptron cannot separate XOR because the four input patterns
    are not linearly separable. Hagan resolves this with a 2-layer feedforward
    network (2-2-1 architecture):
      - Hidden Layer ('hidden', neuronN=2, hardlim):
          * Neuron 1 computes OR   (w = [ 1.0,  1.0], b = -0.5)
          * Neuron 2 computes NAND (w = [-1.0, -1.0], b =  1.5)
      - Output Layer ('xor-out', neuronN=1, hardlim):
          * Neuron 1 computes AND  (w = [ 1.0,  1.0], b = -1.5)
    """
    print("\n=== Example 05: Multilayer XOR Network (Hagan, Ch. 11) ===")

    # All 4 binary input combinations (Q=4 samples, R=2 features)
    P = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ], dtype=DNN.M_DTYPE)

    # Target XOR outputs (Q=4, neuronN=1)
    T = np.array([
        [0.0],  # 0 XOR 0 = 0
        [1.0],  # 0 XOR 1 = 1
        [1.0],  # 1 XOR 0 = 1
        [0.0]   # 1 XOR 1 = 0
    ], dtype=DNN.M_DTYPE)

    # Layer 1 (Hidden): Neuron 1 = OR, Neuron 2 = NAND
    W1 = np.array([
        [1.0,  1.0],
        [-1.0, -1.0]
    ], dtype=DNN.M_DTYPE)

    b1 = np.array([
        [-0.5],
        [1.5]
    ], dtype=DNN.M_DTYPE)

    # Layer 2 (Output): Neuron 1 = AND of hidden outputs
    W2 = np.array([
        [1.0, 1.0]
    ], dtype=DNN.M_DTYPE)

    b2 = np.array([
        [-1.5]
    ], dtype=DNN.M_DTYPE)

    dnn = DNN(
        inputs=[DNN.IN('logic-in', P)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('logic-in', W=W1)],
                b=b1,
                neuronN=2,
                tf=TF.hardlim
            ),
            DNN.LAY(
                id='xor-out',
                cnn=[DNN.LW('hidden', W=W2)],
                b=b2,
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.hardlim
            )
        ]
    )

    dnn.print('more')
    dnn.view()

    print("\n--- XOR Truth Table Verification ---")
    outputs = dnn.sim(prnt='', ret='full')[0]

    print("  p1  p2 | XOR (Out) | Target")
    print("  -------+-----------+-------")
    for inp, out, trg in zip(P, outputs, T):
        p1, p2 = inp.astype(int)
        pred = int(out[0, 0])
        exp = int(trg[0])
        print(f"   {p1}   {p2} |     {pred}     |   {exp}")


def ex_06_function_approximation():
    """
    Chapter 11: Multilayer Perceptron — Nonlinear Function Approximation 
     (Figure 11.11 / nnd11fa).

    Reproduces Hagan et al., 'Neural Network Design', Figure 11.11:
    A 1-5-1 feedforward network (hidden: 5 logsig neurons, output: 1 purelin neuron)
    is trained on the full interval p in [-2, 2] to approximate:
        g(p) = 1 + sin((3 * pi / 2) * p)
    As shown in Figure 11.11, at least S^1 = 5 hidden neurons are required to
    capture all inflection points of this multi-cycle sinusoid accurately.
    """
    print("\n=== Example 06: Function Approximation (Hagan, Ch. 11, Fig. 11.11) ===")

    seed = 43
    np.random.seed(seed)

    # 1. Sample the target curve densely across p in [-2, 2] (Q=81 samples, R=1)
    P = np.linspace(-2.0, 2.0, 81, dtype=DNN.M_DTYPE).reshape(-1, 1)
    T = 1.0 + np.sin(1.5 * np.pi * P)

    # 2. Build 1-5-1 network (5 logsig hidden neurons -> 1 purelin output neuron)
    dnn = DNN(
        inputs=[DNN.IN('p', P)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('p')],
                neuronN=5,
                tf=TF.logsig
            ),
            DNN.LAY(
                id='approx-out',
                cnn=[DNN.LW('hidden')],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 3. Train using Levenberg-Marquardt (TA.NO.LM)
    print("\n--- Training 1-5-1 Network with Levenberg-Marquardt ---")
    dnn.train(TA.NO.LM(epoch=200, goal=1e-5), prnt=True, showTrainGraph=False)

    # 4. Evaluate approximation accuracy on sample points
    print("\n--- Approximation Comparison (Sample Points) ---")
    test_p = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]], dtype=DNN.M_DTYPE)
    preds = dnn.sim(test_p, prnt='', ret='full')[0]

    print("    p   | Target g(p) | Network Out |   Error")
    print("  ------+-------------+-------------+----------")
    for p_val, a_val in zip(test_p.flatten(), preds.flatten()):
        t_val = 1.0 + np.sin(1.5 * np.pi * p_val)
        err = t_val - a_val
        print(f"  {p_val:5.1f} |   {t_val:8.4f}  |   {a_val:8.4f}  | {err:+9.5f}")

    dnn.outTrgCorrGraph()
    dnn.regressionGraph()


def ex_07_adaline_noise_cancellation():
    """
    Chapter 10: Widrow-Hoff Learning — Adaptive Noise Cancellation (nnd10nc).

    Exact benchmark from Hagan et al., 'Neural Network Design' (pp. 315-318):
      - Reference noise: v(k) = 1.2 * sin(2 * pi * k / 3)
      - Corrupted interference: m(k) = 0.12 * sin(2 * pi * k / 3 + pi / 2)
      - Clean signal: s(k) = +/- 0.1 binary message signal
      - Network: 1 purelin neuron (ADALINE), no bias, 2-tap TDL (delay=[0, 1])

    Analytical Wiener-Hopf solution from textbook (Eq. 10.35, p. 317):
      W* = [-0.0577, -0.1155]
    """
    print("\n=== Example 07: ADALINE Adaptive Noise Cancellation (Hagan, Ch. 10) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate textbook signals (Q=120 time steps = 40 full cycles of period 3)
    Q = 120
    k = np.arange(Q, dtype=DNN.M_DTYPE)

    # Reference 60 Hz noise sampled at 180 Hz (3 samples per cycle)
    v = 1.2 * np.sin(2.0 * np.pi * k / 3.0)

    # Phase-shifted and attenuated interference reaching the sensor
    m = 0.12 * np.sin(2.0 * np.pi * k / 3.0 + np.pi / 2.0)

    # Underlying clean signal s(k): +/- 0.1 binary sequence
    s = 0.1 * np.where(np.random.rand(Q) >= 0.5, 1.0, -1.0)

    # Total measured signal t(k) = s(k) + m(k)
    t = s + m

    P = v.reshape(-1, 1)
    T = t.reshape(-1, 1)

    # 2. Build ADALINE: purelin neuron, no bias, 2-tap Tapped Delay Line
    dnn = DNN(
        inputs=[DNN.IN('ref-noise', P)],
        layers=[
            DNN.LAY(
                id='adaline',
                cnn=[DNN.LW('ref-noise', delay=[0, 1], W=0.0)],
                b='no',
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 3. Train using Steepest Descent (TA.SGD.BGD) matching Chapter 10
    # Note: goal is set to 0.01 because the irreducible clean signal s(k) has
    #  variance 0.1^2 = 0.01
    print("\n--- Training ADALINE with Steepest Descent (TA.SGD.BGD) ---")
    dnn.train(TA.SGD.BGD(epoch=500, lr=0.1, goal=0.0102),
              prnt=True, showTrainGraph=False)

    # 4. Extract recovered clean signal e(k) = t(k) - a(k)
    predicted_noise = dnn.sim(prnt='', ret='full')[0].flatten()
    recovered_signal = t - predicted_noise

    mse_before = np.mean((t[1:] - s[1:]) ** 2)
    mse_after = np.mean((recovered_signal[1:] - s[1:]) ** 2)

    print(
        f"\nLearned Weights W:      {np.round(dnn._layers[0]._cnn[0]._W.flatten(), 4).tolist()}")
    print("Book Analytical W*:     [-0.0577, -0.1155]")
    print(f"MSE Before Filtering:   {mse_before:.6f}")
    print(f"MSE After Filtering:    {mse_after:.6f}")

    dnn.outTrgCorrGraph()


def ex_08_bayesian_regularization():
    """
    Chapter 13: Generalization — Bayesian Regularization (TA.NO.BR / nnd13br).

    Reproduces Hagan et al., 'Neural Network Design' (Chapter 13, pp. 482-485):
    An oversized 1-10-1 network (tansig -> purelin, 31 parameters) is trained on
    a small, noisy dataset (Q=21 samples):
        t(p) = 1 + sin((pi / 4) * p) + noise,   p in [-2, 2]

    Bayesian Regularization minimizes F = alpha * E_w + beta * E_d, automatically
    pruning excess degrees of freedom (effective parameters gamK << 31) so the
    network recovers the smooth sine wave instead of overfitting the noise.
    """
    print("\n=== Example 08: Bayesian Regularization (Hagan, Ch. 13) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Small noisy training set (Q=21 points across [-2, 2])
    P = np.linspace(-2.0, 2.0, 21, dtype=DNN.M_DTYPE).reshape(-1, 1)
    clean_T = 1.0 + np.sin((np.pi / 4.0) * P)
    noise = 0.15 * np.random.randn(*P.shape).astype(DNN.M_DTYPE)
    noisy_T = clean_T + noise

    # 2. Oversized 1-10-1 network (31 weights & biases > 21 samples)
    dnn = DNN(
        inputs=[DNN.IN('p', P)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('p')],
                neuronN=10,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='reg-out',
                cnn=[DNN.LW('hidden')],
                neuronN=1,
                target=DNN.TRG(noisy_T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 3. Train with Bayesian Regularization (no validation split needed)
    print("\n--- Training Oversized 1-10-1 Network with TA.NO.BR ---")
    dnn.train(TA.NO.BR(epoch=300, goal=1e-4), prnt=True, showTrainGraph=False)

    # 4. Compare noisy training fit vs. generalization on dense noise-free grid
    train_preds = dnn.sim(P, prnt='', ret='full')[0].reshape(-1, 1)
    mse_noisy_train = np.mean((train_preds - noisy_T) ** 2)

    fine_P = np.linspace(-2.0, 2.0, 101, dtype=DNN.M_DTYPE).reshape(-1, 1)
    fine_clean_T = 1.0 + np.sin((np.pi / 4.0) * fine_P)
    fine_preds = dnn.sim(fine_P, prnt='', ret='full')[0].reshape(-1, 1)
    mse_true_curve = np.mean((fine_preds - fine_clean_T) ** 2)

    print(f"\nMSE vs. Noisy Training Data:   {mse_noisy_train:.5f}")
    print(f"MSE vs. True Noise-Free Curve: {mse_true_curve:.5f}")

    dnn.outTrgCorrGraph()


def ex_09_ftdnn_nonlinear_system_id():
    """
    Chapter 14: Dynamic Neural Networks — Focused Time-Delay Neural Network (FTDNN).

    Demonstrates dynamic nonlinear system identification (Hagan, Ch. 14):
    A nonlinear plant generates output y(k) from current and delayed inputs:
        y(k) = 0.6 * sin(pi * u(k)) + 0.3 * u(k-1) - 0.2 * u(k-2)^2

    A 2-layer FTDNN places a Tapped Delay Line (delay=[0, 1, 2]) at the input
    layer ('tdl-hidden', neuronN=6, tansig) followed by a static linear output
    layer ('plant-out', neuronN=1, purelin), trained via Levenberg-Marquardt
    (TA.NO.LM with TA.DRV.RTRL.jacob).
    """
    print("\n=== Example 09: Focused Time-Delay Neural Network (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate multi-frequency excitation sequence u(k) (Q=150 time steps)
    Q = 150
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u = 0.6 * np.sin(2.0 * np.pi * t / 25.0) + 0.4 * \
        np.cos(2.0 * np.pi * t / 11.0)

    # 2. Simulate true nonlinear dynamic plant with input memory (delays 0, 1, 2)
    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        u0 = u[k]
        u1 = u[k - 1] if k >= 1 else 0.0
        u2 = u[k - 2] if k >= 2 else 0.0
        y[k] = 0.6 * np.sin(np.pi * u0) + 0.3 * u1 - 0.2 * (u2 ** 2)

    P = u.reshape(-1, 1)
    T = y.reshape(-1, 1)

    # 3. Build Focused Time-Delay Neural Network (FTDNN)
    dnn = DNN(
        inputs=[DNN.IN('u', P)],
        layers=[
            DNN.LAY(
                id='tdl-hidden',
                cnn=[DNN.LW('u', delay=[0, 1, 2])],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='plant-out',
                cnn=[DNN.LW('tdl-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    TA.DRV.prntStates(dnn)
    dnn.view()

    # 4. Train FTDNN using Levenberg-Marquardt (RTRL Jacobian)
    print("\n--- Training FTDNN with Levenberg-Marquardt ---")
    dnn.train(TA.NO.LM(epoch=150, goal=1e-5), prnt=True, showTrainGraph=False)

    preds = dnn.sim(prnt='', ret='full')[0].flatten()
    mse = np.mean((preds - y) ** 2)
    print(f"\nFTDNN Dynamic Trajectory MSE across {Q} steps: {mse:.6f}")

    dnn.outTrgCorrGraph()


def ex_10_elman_recurrent_sequence():
    """
    Chapter 14: Dynamic Neural Networks — Layer-Recurrent (Elman) Network.

    Demonstrates a true internal state-space recurrent network (Hagan, Ch. 14):
    The hidden layer ('state-hidden', neuronN=5, tansig) has a unit-delay
    recurrent self-connection (delay=1), allowing it to maintain internal memory
    and compute a cumulative/leaky integration of a pulse train:
        y(k) = 0.7 * y(k-1) + 0.5 * u(k)

    Trained with Levenberg-Marquardt (TA.NO.LM), which computes full dynamic
    recurrent sensitivities through time via TA.DRV.RTRL.jacob.
    """
    print("\n=== Example 10: Elman Layer-Recurrent Network (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate a sparse input pulse sequence u(k) (Q=100 time steps)
    Q = 100
    u = np.zeros(Q, dtype=DNN.M_DTYPE)
    for idx in range(5, Q, 15):
        u[idx] = 1.0 if (idx // 15) % 2 == 0 else -0.8

    # 2. True recursive state response: y(k) = 0.7 * y(k-1) + 0.5 * u(k)
    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y_prev = y[k - 1] if k >= 1 else 0.0
        y[k] = 0.7 * y_prev + 0.5 * u[k]

    P = u.reshape(-1, 1)
    T = y.reshape(-1, 1)

    # 3. Build 2-layer Elman Recurrent Network
    dnn = DNN(
        inputs=[DNN.IN('pulse_in', P)],
        layers=[
            DNN.LAY(
                id='state-hidden',
                cnn=[
                    DNN.LW('pulse_in', delay=0),
                    # Recurrent hidden state feedback
                    DNN.LW('state-hidden', delay=1)
                ],
                neuronN=5,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='seq-out',
                cnn=[DNN.LW('state-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    TA.DRV.prntStates(dnn)
    dnn.view()

    # 4. Train recurrent network via Levenberg-Marquardt
    print("\n--- Training Elman Recurrent Network with Levenberg-Marquardt ---")
    dnn.train(TA.NO.LM(epoch=150, goal=1e-5), prnt=True, showTrainGraph=False)

    preds = dnn.sim(prnt='', ret='full')[0].flatten()
    mse = np.mean((preds - y) ** 2)
    print(f"\nElman Sequence Tracking MSE across {Q} steps: {mse:.6f}")

    dnn.outTrgCorrGraph()


def ex_11_narx_nonlinear_autoregressive():
    """
    Chapter 14: Dynamic Neural Networks — NARX (Nonlinear AutoRegressive with eXogenous inputs).

    Classic dynamic system modeling benchmark from Hagan et al., 'Neural Network Design':
    A nonlinear dynamical system where the current output y(k) depends recursively
    on both past outputs y(k-1), y(k-2) AND current/past exogenous inputs u(k), u(k-1):
        y(k) = (0.8 * y(k-1) + 0.2 * u(k) - 0.15 * u(k-1)) / (1 + y(k-1)^2)

    Architecture:
      - Hidden layer ('narx-hidden', neuronN=6, tansig) receives:
          * Exogenous input 'u' with delay=[0, 1]
          * Output layer 'narx_out' feedback with delay=[1, 2]
      - Output layer ('narx_out', neuronN=1, purelin) predicts y(k) in closed loop.
    """
    print("\n=== Example 11: Closed-Loop NARX Network (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate smooth varying exogenous control input u(k) (Q=160 time steps)
    Q = 160
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u = 0.8 * np.sin(2.0 * np.pi * t / 30.0) + 0.4 * \
        np.sin(2.0 * np.pi * t / 13.0)

    # 2. Simulate true nonlinear autoregressive plant
    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        u0 = u[k]
        u1 = u[k - 1] if k >= 1 else 0.0
        y1 = y[k - 1] if k >= 1 else 0.0
        y[k] = (0.8 * y1 + 0.2 * u0 - 0.15 * u1) / (1.0 + y1 ** 2)

    P = u.reshape(-1, 1)
    T = y.reshape(-1, 1)

    # 3. Build Closed-Loop NARX Network (output feeds back into hidden layer
    #    with delay=[1, 2])
    dnn = DNN(
        inputs=[DNN.IN('u', P)],
        layers=[
            DNN.LAY(
                id='narx-hidden',
                cnn=[
                    DNN.LW('u', delay=[0, 1]),
                    # Output-to-hidden recurrent feedback
                    DNN.LW('narx-out', delay=[1, 2])
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='narx-out',
                cnn=[DNN.LW('narx-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    TA.DRV.prntStates(dnn)
    dnn.view()

    # 4. Train closed-loop NARX via Levenberg-Marquardt (RTRL Jacobian)
    print("\n--- Training Closed-Loop NARX Network with Levenberg-Marquardt ---")
    dnn.train(TA.NO.LM(epoch=150, goal=1e-5), prnt=True, showTrainGraph=False)

    # 5. Test generalization on a brand-new unseen control sequence
    u_test = 0.7 * np.cos(2.0 * np.pi * t / 22.0) - \
        0.3 * np.sin(2.0 * np.pi * t / 9.0)
    y_test = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        u0 = u_test[k]
        u1 = u_test[k - 1] if k >= 1 else 0.0
        y1 = y_test[k - 1] if k >= 1 else 0.0
        y_test[k] = (0.8 * y1 + 0.2 * u0 - 0.15 * u1) / (1.0 + y1 ** 2)

    preds_test = dnn.sim(u_test.reshape(-1, 1), prnt='',
                         ret='full')[0].flatten()
    mse_test = np.mean((preds_test - y_test) ** 2)
    print(
        f"\nClosed-Loop NARX Generalization MSE on Unseen Input: {mse_test:.6f}")

    dnn.outTrgCorrGraph()


def ex_12_hagan_p14_2_network():
    """
    Chapter 14: Dynamic Neural Networks — Complex Multi-Branch Network (Figure P14.2).

    Reproduces Hagan et al., 'Neural Network Design', Problem P14.1 / Figure P14.2:
    A 10-layer multi-branch dynamic network combining:
      - Two parallel processing streams (upper stream: layers 3->4->5->6,
        lower stream: layers 7->8->9) merging at output layer 10
      - Cross-stream skip connections (2->6, 7->4, 4->9)
      - Single-step recurrent feedback loops (2->2, 4->4)
      - Inter-layer delays (3->4 with delay=1, 8->9 with delay=1)
      - Multi-tap Tapped Delay Line between layers (5->6 with delay=[0, 1])

    Practical Application:
      Multi-sensor nonlinear system identification & state estimation, where
      3 correlated sensor channels feed both fast kinematic pathways (zero-delay
      skip branches) and slow internal memory pathways (recurrent & delayed branches)
      to predict a composite system response y(k).
    """
    print("\n=== Example 12: Hagan Figure P14.2 Complex Dynamic Network (Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate 3-channel dynamic sensor input sequence (Q=120 time steps, R=3)
    Q = 120
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u1 = 0.6 * np.sin(2.0 * np.pi * t / 24.0)
    u2 = 0.5 * np.cos(2.0 * np.pi * t / 15.0)
    u3 = 0.4 * np.sin(2.0 * np.pi * t / 9.0 + 0.5)
    P = np.column_stack([u1, u2, u3])

    # 2. Synthetic nonlinear dynamic plant with memory (target y(k), Q x 1)
    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y_prev = y[k - 1] if k >= 1 else 0.0
        u1_prev = u1[k - 1] if k >= 1 else 0.0
        u2_prev = u2[k - 1] if k >= 1 else 0.0
        y[k] = 0.5 * np.tanh(u1[k] + u2_prev - 0.5 * u3[k]
                             ) + 0.35 * y_prev + 0.2 * u1_prev
    T = y.reshape(-1, 1)

    # 3. Build the exact 10-layer Figure P14.2 architecture
    dnn = DNN(
        inputs=[DNN.IN('p', P)],
        layers=[
            # Layer 1: (2x3) from input p
            DNN.LAY(
                id='L1',
                cnn=[DNN.LW('p', delay=0)],
                neuronN=2,
                tf=TF.tansig
            ),
            # Layer 2: (3x2) from L1 + (3x3) recurrent self-loop (delay=1)
            DNN.LAY(
                id='L2',
                cnn=[
                    DNN.LW('L1', delay=0),
                    DNN.LW('L2', delay=1)
                ],
                neuronN=3,
                tf=TF.tansig
            ),
            # Layer 3: (2x3) from L2
            DNN.LAY(
                id='L3',
                cnn=[DNN.LW('L2', delay=0)],
                neuronN=2,
                tf=TF.tansig
            ),
            # Layer 7: (2x3) from L2 (defined before L4 so zero-delay L7->L4
            # executes in order)
            DNN.LAY(
                id='L7',
                cnn=[DNN.LW('L2', delay=0)],
                neuronN=2,
                tf=TF.tansig
            ),
            # Layer 4: (1x2) from L3 (delay=1) + (1x2) from L7 (delay=0) + (1x1)
            # self-loop (delay=1)
            DNN.LAY(
                id='L4',
                cnn=[
                    DNN.LW('L3', delay=1),
                    DNN.LW('L7', delay=0),
                    DNN.LW('L4', delay=1)
                ],
                neuronN=1,
                tf=TF.tansig
            ),
            # Layer 5: (2x1) from L4
            DNN.LAY(
                id='L5',
                cnn=[DNN.LW('L4', delay=0)],
                neuronN=2,
                tf=TF.tansig
            ),
            # Layer 6: (4x2*2) from L5 with TDL delay=[0, 1] + (4x3) skip from L2
            DNN.LAY(
                id='L6',
                cnn=[
                    DNN.LW('L5', delay=[0, 1]),
                    DNN.LW('L2', delay=0)
                ],
                neuronN=4,
                tf=TF.tansig
            ),
            # Layer 8: (3x2) from L7
            DNN.LAY(
                id='L8',
                cnn=[DNN.LW('L7', delay=0)],
                neuronN=3,
                tf=TF.tansig
            ),
            # Layer 9: (2x3) from L8 (delay=1) + (2x1) skip from L4
            DNN.LAY(
                id='L9',
                cnn=[
                    DNN.LW('L8', delay=1),
                    DNN.LW('L4', delay=0)
                ],
                neuronN=2,
                tf=TF.tansig
            ),
            # Layer 10 (Output): (1x4) from L6 + (1x2) from L9, purelin
            DNN.LAY(
                id='L10-out',
                cnn=[
                    DNN.LW('L6', delay=0),
                    DNN.LW('L9', delay=0)
                ],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # Verify that TA.DRV automatically identifies the exact blue X and U sets
    # shown in Hagan Figure P14.2!
    TA.DRV.prntStates(dnn)

    # 4. Train the 10-layer dynamic network with Levenberg-Marquardt (RTRL Jacobian)
    print("\n--- Training 10-Layer Figure P14.2 Network (TA.NO.LM) ---")
    dnn.train(TA.NO.LM(epoch=100, goal=1e-4), prnt=True, showTrainGraph=False)

    preds = dnn.sim(prnt='', ret='full')[0].flatten()
    mse = np.mean((preds - y) ** 2)
    print(f"\nFigure P14.2 Network Trajectory MSE across {Q} steps: {mse:.6f}")

    dnn.outTrgCorrGraph()


def ex_13_dtdnn_distributed_delay():
    """
    Chapter 14: Dynamic Neural Networks — Distributed Time-Delay Network (DTDNN).

    Unlike a Focused TDNN (Example 09) where delays appear only at the input,
    a Distributed TDNN places tapped delay lines across BOTH the input layer
    and hidden-to-output connections. This creates hierarchical temporal
    receptive fields suited for multi-scale sequence modeling (e.g., phoneme/
    envelope detection or multi-step nonlinear filtering).
    """
    print("\n=== Example 13: Distributed Time-Delay Network (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate chirp/multi-tone signal u(k) (Q=160 time steps)
    Q = 160
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u = np.sin(2.0 * np.pi * t / 20.0) * np.cos(2.0 * np.pi * t / 45.0)

    # 2. Target response: nonlinear combination spanning 4 time steps of memory
    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        u0 = u[k]
        u1 = u[k - 1] if k >= 1 else 0.0
        u2 = u[k - 2] if k >= 2 else 0.0
        u3 = u[k - 3] if k >= 3 else 0.0
        y[k] = np.tanh(0.8 * u0 - 0.5 * u1) + 0.4 * (u2 * u3)

    P = u.reshape(-1, 1)
    T = y.reshape(-1, 1)

    # 3. Build 2-layer DTDNN: delays at BOTH 'tdl-1' (delay=[0, 1]) and 'tdl-out'
    #  (delay=[0, 1, 2])
    dnn = DNN(
        inputs=[DNN.IN('u', P)],
        layers=[
            DNN.LAY(
                id='tdl-1',
                cnn=[DNN.LW('u', delay=[0, 1])],
                neuronN=5,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='tdl-out',
                cnn=[DNN.LW('tdl-1', delay=[0, 1, 2])],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 4. Train using Scaled Conjugate Gradient (TA.CGM.SCG with BPTT)
    print("\n--- Training DTDNN with Scaled Conjugate Gradient (TA.CGM.SCG) ---")
    dnn.train(TA.CGM.SCG(epoch=300, goal=1e-5),
              prnt=True, showTrainGraph=False)

    preds = dnn.sim(prnt='', ret='full')[0].flatten()
    mse = np.mean((preds - y) ** 2)
    print(f"\nDTDNN Distributed Memory MSE across {Q} steps: {mse:.6f}")

    dnn.outTrgCorrGraph()


def ex_14_mimo_coupled_dynamic_system():
    """
    Chapter 14: Dynamic Neural Networks — Multi-Input / Multi-Output (MIMO) Coupled System.

    Demonstrates the framework's native multi-input (`DNN.IN`) and multi-output
     capabilities on a coupled two-tank 
    thermal-mechanical plant:
      - Input 1 (`heater`, R=1): thermal power u1(k)
      - Input 2 (`valve`, R=2):  flow rate & ambient disturbance [u2(k), u3(k)]
      - Output 1 (`temp-out`, neuronN=1): coupled temperature state y1(k)
      - Output 2 (`press-out`, neuronN=2): pressure & flow states [y2_a(k), y2_b(k)]
    """
    print("\n=== Example 14: MIMO Coupled Dynamic System (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    Q = 140
    t = np.arange(Q, dtype=DNN.M_DTYPE)

    # 1. Two independent input streams with different feature dimensions R
    u1 = 0.7 * np.sin(2.0 * np.pi * t / 28.0)                    # R = 1
    # R = 2 (col 0)
    u2_a = 0.5 * np.cos(2.0 * np.pi * t / 18.0)
    u2_b = 0.4 * np.sin(2.0 * np.pi * t / 10.0 +
                        0.3)            # R = 2 (col 1)

    P1 = u1.reshape(-1, 1)
    P2 = np.column_stack([u2_a, u2_b])

    # 2. Simulate coupled nonlinear MIMO plant
    y1 = np.zeros(Q, dtype=DNN.M_DTYPE)
    y2 = np.zeros((Q, 2), dtype=DNN.M_DTYPE)

    for k in range(Q):
        y1_prev = y1[k - 1] if k >= 1 else 0.0
        y2a_prev = y2[k - 1, 0] if k >= 1 else 0.0
        y1[k] = 0.5 * y1_prev + 0.4 * np.tanh(u1[k] - 0.5 * u2_a[k])
        y2[k, 0] = 0.4 * y2a_prev + 0.3 * u2_a[k] + 0.25 * y1_prev
        y2[k, 1] = 0.6 * np.sin(u1[k] + u2_b[k]) - 0.2 * y1[k]

    T1 = y1.reshape(-1, 1)
    T2 = y2

    # 3. Build MIMO recurrent network with shared hidden state and dual output heads
    dnn = DNN(
        inputs=[
            DNN.IN('heater', P1),
            DNN.IN('valve', P2)
        ],
        layers=[
            DNN.LAY(
                id='coupled-state',
                cnn=[
                    DNN.LW('heater', delay=[0, 1]),
                    DNN.LW('valve', delay=0),
                    DNN.LW('coupled-state', delay=1)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='temp-out',
                cnn=[DNN.LW('coupled-state', delay=0)],
                neuronN=1,
                target=DNN.TRG(T1),
                tf=TF.purelin
            ),
            DNN.LAY(
                id='press-out',
                cnn=[
                    DNN.LW('coupled-state', delay=0),
                    DNN.LW('temp-out', delay=0)
                ],
                neuronN=2,
                target=DNN.TRG(T2),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 4. Train both output heads jointly via Levenberg-Marquardt
    print("\n--- Training MIMO Network with Levenberg-Marquardt ---")
    dnn.train(TA.NO.LM(epoch=150, goal=1e-5), prnt=True, showTrainGraph=False)

    out1, out2 = dnn.sim(prnt='short', ret='full')
    mse1 = np.mean((out1.flatten() - y1) ** 2)
    mse2 = np.mean((out2.reshape(Q, 2) - y2) ** 2)
    print(f"\nMIMO Output 1 ('temp-out') MSE:  {mse1:.6f}")
    print(f"MIMO Output 2 ('press-out') MSE: {mse2:.6f}")

    dnn.outTrgCorrGraph()


def ex_15_nonlinear_plant_reference_control():
    """
    Chapter 14 / 15: Neurocontrol — Model Reference Adaptive Control (MRAC) Tracking.

    Demonstrates a closed-loop neural controller cascaded with a pre-trained
    (frozen) dynamic plant model—a hallmark architecture in Hagan's dynamic
    control chapters:
      1. Stage 1 (System ID): Train a recurrent plant emulator (`plant`) on
         open-loop input/output data: y_p(k) = 0.6 * y_p(k-1) + 0.5 * tanh(u(k)).
      2. Stage 2 (Controller Synthesis): Cascade a recurrent neural controller
         (`controller`) ahead of the plant (`u(k) = controller(r(k), y_p(k-1))`)
         so the closed-loop plant output y_p(k) tracks a desired reference model
         trajectory y_ref(k) = 0.5 * y_ref(k-1) + 0.5 * r(k).
    """
    print("\n=== Example 15: Closed-Loop Neural Reference Control (Hagan, Ch. 14-15) ===")

    seed = 42
    np.random.seed(seed)

    Q = 150
    t = np.arange(Q, dtype=DNN.M_DTYPE)

    # --- Stage 1: Identify the Nonlinear Plant ---
    u_id = 0.9 * np.sin(2.0 * np.pi * t / 25.0) + 0.4 * \
        np.cos(2.0 * np.pi * t / 9.0)
    y_id = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y_prev = y_id[k - 1] if k >= 1 else 0.0
        y_id[k] = 0.6 * y_prev + 0.5 * np.tanh(u_id[k])

    plant_net = DNN(
        inputs=[DNN.IN('u', u_id.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='plant-hidden',
                cnn=[
                    DNN.LW('u', delay=0),
                    DNN.LW('plant-out', delay=1)
                ],
                neuronN=4,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='plant-out',
                cnn=[DNN.LW('plant-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(y_id.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    plant_net.print('more')
    plant_net.view()

    print("\n--- Stage 1: Identifying Nonlinear Plant ---")
    plant_net.train(TA.NO.LM(epoch=100, goal=1e-6),
                    prnt=True, showTrainGraph=False)

    # --- Stage 2: Build Closed-Loop Controller + Plant Cascade ---
    # Reference command r(k) (square/step-like reference waveform)
    r = 0.5 * np.sign(np.sin(2.0 * np.pi * t / 50.0))
    y_ref = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        yr_prev = y_ref[k - 1] if k >= 1 else 0.0
        y_ref[k] = 0.5 * yr_prev + 0.5 * r[k]

    # Transfer identified plant weights into the closed-loop cascade
    W_p_in = np.copy(plant_net._layers[0]._cnn[0]._W)
    W_p_fb = np.copy(plant_net._layers[0]._cnn[1]._W)
    b_p_hid = np.copy(plant_net._layers[0]._b)
    W_p_out = np.copy(plant_net._layers[1]._cnn[0]._W)
    b_p_out = np.copy(plant_net._layers[1]._b)

    mrac_net = DNN(
        inputs=[DNN.IN('ref-cmd', r.reshape(-1, 1))],
        layers=[
            # Neural Controller (learns control law u(k) from r(k) &
            # delayed plant output)
            DNN.LAY(
                id='ctrl-hidden',
                cnn=[
                    DNN.LW('ref-cmd', delay=[0, 1]),
                    DNN.LW('plant-out', delay=1)
                ],
                neuronN=5,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='ctrl-u',
                cnn=[DNN.LW('ctrl-hidden', delay=0)],
                neuronN=1,
                tf=TF.tansig
            ),
            # Plant Model (initialized with identified plant weights)
            DNN.LAY(
                id='plant-hidden',
                cnn=[
                    DNN.LW('ctrl-u', delay=0, W=W_p_in),
                    DNN.LW('plant-out', delay=1, W=W_p_fb)
                ],
                b=b_p_hid,
                neuronN=4,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='plant-out',
                cnn=[DNN.LW('plant-hidden', delay=0, W=W_p_out)],
                b=b_p_out,
                neuronN=1,
                target=DNN.TRG(y_ref.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    mrac_net.print('more')
    mrac_net.view()

    print("\n--- Stage 2: Training Closed-Loop MRAC System ---")
    mrac_net.train(TA.NO.LM(epoch=120, goal=1e-5),
                   prnt=True, showTrainGraph=False)
    y_tracked = mrac_net.sim(prnt='', ret='full')[0].flatten()
    track_mse = np.mean((y_tracked - y_ref) ** 2)
    print(
        f"\nClosed-Loop Reference Tracking MSE across {Q} steps: {track_mse:.6f}")

    mrac_net.outTrgCorrGraph()


def ex_16_pattern_recognition_digits():
    """
    Chapter 11 / 13: Pattern Recognition & Early Stopping (nnd13es / plotconfusion).

    Demonstrates multi-class pattern classification with dataset splitting
    (`dataDivRat=[0.7, 0.15, 0.15]`), validation-based early stopping
    (`max_fail=6`), and the framework's built-in diagnostic plots
    (`confusionGraph` and `patternGraph` with 2D bitmap rendering).

    Task: Classify 5x5 binary pixel patterns (R=25) into 4 geometric classes:
      - Class 0: Cross ('+')
      - Class 1: Square ('[]')
      - Class 2: Diagonal ('/')
      - Class 3: Horizontal Bars ('=')
    """
    print("\n=== Example 16: Pattern Recognition & Confusion Matrix (Hagan, Ch. 11/13) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Define four 5x5 prototype bitmaps (flattened to R=25)
    proto_cross = np.array([
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        1, 1, 1, 1, 1,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0
    ], dtype=DNN.M_DTYPE)

    proto_square = np.array([
        1, 1, 1, 1, 1,
        1, 0, 0, 0, 1,
        1, 0, 0, 0, 1,
        1, 0, 0, 0, 1,
        1, 1, 1, 1, 1
    ], dtype=DNN.M_DTYPE)

    proto_diag = np.array([
        0, 0, 0, 0, 1,
        0, 0, 0, 1, 0,
        0, 0, 1, 0, 0,
        0, 1, 0, 0, 0,
        1, 0, 0, 0, 0
    ], dtype=DNN.M_DTYPE)

    proto_bars = np.array([
        1, 1, 1, 1, 1,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1
    ], dtype=DNN.M_DTYPE)

    prototypes = [proto_cross, proto_square, proto_diag, proto_bars]
    class_names = ['Cross', 'Square', 'Diag', 'Bars']

    # 2. Generate Q=200 noisy samples (50 per class) with random pixel flips/jitter
    samples_per_class = 50
    P_list, T_list = [], []
    for cls_idx, proto in enumerate(prototypes):
        one_hot = np.zeros(4, dtype=DNN.M_DTYPE)
        one_hot[cls_idx] = 1.0
        for _ in range(samples_per_class):
            noisy = proto + 0.25 * np.random.randn(25).astype(DNN.M_DTYPE)
            # Randomly flip 1 to 2 pixels to simulate sensor occlusion
            flip_idx = np.random.choice(25, size=2, replace=False)
            noisy[flip_idx] = 1.0 - noisy[flip_idx]
            P_list.append(noisy)
            T_list.append(one_hot)

    perm = np.random.permutation(len(P_list))
    P = np.array(P_list, dtype=DNN.M_DTYPE)[perm]
    T = np.array(T_list, dtype=DNN.M_DTYPE)[perm]

    # 3. Build 25-12-4 classifier with 70/15/15 train/test/validation split
    dnn = DNN(
        inputs=[DNN.IN('bitmap', P)],
        layers=[
            DNN.LAY(
                id='feat-hidden',
                cnn=[DNN.LW('bitmap')],
                neuronN=12,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='class-out',
                cnn=[DNN.LW('feat-hidden')],
                neuronN=4,
                target=DNN.TRG(T),
                tf=TF.logsig
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 4. Train with Resilient Backpropagation (TA.SGD.RBP) & validation early stopping
    print("\n--- Training Pattern Classifier with RBP & Early Stopping (max_fail=6) ---")
    dnn.train(TA.SGD.RBP(epoch=400, goal=1e-3, max_fail=6),
              prnt=True, showTrainGraph=False)

    # 5. Evaluate test accuracy and display confusion & pattern grids
    test_preds = dnn.sim('test', prnt='short', ret='full')[0]
    test_trgs = dnn._layers[1]._extSimTrg
    acc = np.mean(np.argmax(test_preds, axis=1) ==
                  np.argmax(test_trgs, axis=1)) * 100.0
    print(f"\nTest Set Classification Accuracy: {acc:.2f}%")

    dnn.confusionGraph(classNames=class_names)
    dnn.patternGraph(inp='test', imgShape=(
        5, 5), classNames=class_names, maxSamples=16)


def ex_17_chaotic_time_series_forecasting():
    """
    Chapter 14: Dynamic Neural Networks — Chaotic Time-Series Prediction (Mackey-Glass).

    Classic nonlinear time-series benchmark (Hagan, Ch. 14):
    Predicts future values x(t + 6) of the chaotic Mackey-Glass delay-differential
    equation using a multi-tap Tapped Delay Line over past observations
    [x(t), x(t-6), x(t-12), x(t-18)] (implemented via sparse delay list [0, 6, 12, 18]).

    Demonstrates:
      - Non-contiguous delay tap list `delay=[0, 6, 12, 18]`
      - Multi-step forecasting accuracy on unseen future trajectory
    """
    print("\n=== Example 17: Chaotic Mackey-Glass Time-Series Forecasting (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Integrate discrete Mackey-Glass equation (tau = 17, chaotic regime)
    total_steps = 450
    tau = 17
    x = np.zeros(total_steps + tau + 10, dtype=DNN.M_DTYPE)
    x[:tau + 1] = 1.2 + 0.1 * np.sin(np.arange(tau + 1))

    for t in range(tau, len(x) - 1):
        x_tau = x[t - tau]
        x[t + 1] = x[t] + (0.2 * x_tau) / (1.0 + x_tau ** 10) - 0.1 * x[t]

    # Discard initial transient and define 6-step-ahead prediction target
    series = x[50:400]
    horizon = 6
    P = series[:-horizon].reshape(-1, 1)
    T = series[horizon:].reshape(-1, 1)

    # 2. Build 1-10-1 TDNN with sparse embedding delays [0, 6, 12, 18]
    dnn = DNN(
        inputs=[DNN.IN('mg-series', P)],
        layers=[
            DNN.LAY(
                id='embed-hidden',
                cnn=[DNN.LW('mg-series', delay=[0, 6, 12, 18])],
                neuronN=10,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='forecast-out',
                cnn=[DNN.LW('embed-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('more')
    dnn.view()

    # 3. Train using BFGS Quasi-Newton (TA.NO.QN)
    print("\n--- Training Mackey-Glass Forecaster with BFGS Quasi-Newton (TA.NO.QN) ---")
    dnn.train(TA.NO.QN(epoch=200, goal=1e-5), prnt=True, showTrainGraph=False)

    # 4. Evaluate on unseen future segment of the chaotic attractor
    future_series = x[400:400 + 80 + horizon]
    P_future = future_series[:-horizon].reshape(-1, 1)
    T_future = future_series[horizon:].reshape(-1, 1)

    preds = dnn.sim(P_future, T_future, prnt='short', ret='full')[0]
    # Skip first 18 steps while the tapped delay line fills up
    valid_mse = np.mean((preds[18:] - T_future[18:]) ** 2)
    print(
        f"\nOut-of-Sample 6-Step Forecast MSE (post-TDL warmup): {valid_mse:.6f}")

    dnn.regressionGraph()
    dnn.outTrgCorrGraph()


def ex_18_inverse_plant_control():
    """
    Chapter 14 / 15: Neurocontrol — Direct Inverse Dynamic Control.

    Demonstrates training a neural network to learn the inverse dynamics of a
    nonlinear plant (Hagan, Ch. 14/15):
      - Forward Plant:  y(k) = 0.5 * y(k-1) + 0.8 * u(k) + 0.3 * u(k)^3
      - Inverse Model:  u(k) = f_inv(y(k), y(k-1))

    Once trained on random plant excitation data, the inverse controller receives
    a desired reference trajectory y_ref(k) directly and computes the control
    signal u_hat(k) needed to drive the true nonlinear plant to follow y_ref(k).
    """
    print("\n=== Example 18: Direct Inverse Dynamic Plant Control (Hagan, Ch. 14-15) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate rich open-loop excitation u(k) and record plant response y(k)
    Q = 200
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u_train = 0.7 * np.sin(2.0 * np.pi * t / 23.0) + \
        0.4 * np.cos(2.0 * np.pi * t / 11.0)

    y_train = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y_prev = y_train[k - 1] if k >= 1 else 0.0
        y_train[k] = 0.5 * y_prev + 0.8 * u_train[k] + 0.3 * (u_train[k] ** 3)

    # 2. Train Inverse Model: input = y(k) with delay=[0, 1] -> target = u(k)
    inv_dnn = DNN(
        inputs=[DNN.IN('y-plant', y_train.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='inv-hidden',
                cnn=[DNN.LW('y-plant', delay=[0, 1])],
                neuronN=8,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='u-cmd',
                cnn=[DNN.LW('inv-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(u_train.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    inv_dnn.print('more')
    inv_dnn.view()

    print("\n--- Training Inverse Plant Model with Levenberg-Marquardt ---")
    inv_dnn.train(TA.NO.LM(epoch=150, goal=1e-6),
                  prnt=True, showTrainGraph=False)

    # 3. Apply trained inverse controller to track a brand-new reference trajectory
    Q_test = 100
    t_test = np.arange(Q_test, dtype=DNN.M_DTYPE)
    y_desired = 0.6 * np.sin(2.0 * np.pi * t_test / 35.0) + \
        0.25 * np.sin(2.0 * np.pi * t_test / 14.0)

    # Controller generates control commands u_cmd(k) from desired output trajectory
    u_cmd = inv_dnn.sim(y_desired.reshape(-1, 1),
                        prnt='', ret='full')[0].flatten()

    # Feed generated control commands into the true nonlinear plant
    y_actual = np.zeros(Q_test, dtype=DNN.M_DTYPE)
    for k in range(Q_test):
        y_prev = y_actual[k - 1] if k >= 1 else 0.0
        y_actual[k] = 0.5 * y_prev + 0.8 * u_cmd[k] + 0.3 * (u_cmd[k] ** 3)

    ctrl_mse = np.mean((y_actual[1:] - y_desired[1:]) ** 2)
    print(f"\nInverse Control Trajectory Tracking MSE: {ctrl_mse:.6f}")

    inv_dnn.outTrgCorrGraph()


def ex_19_series_parallel_to_parallel_narx():
    """
    Chapter 14: Dynamic Neural Networks — Series-Parallel vs. Parallel NARX.

    Demonstrates the classic two-phase NARX workflow from Hagan, Ch. 14:
      1. Series-Parallel (Open-Loop) Training: Because true past plant outputs
         y(k-1), y(k-2) are available during data collection, they are fed as
         a static external input (`y-hist`) alongside `u(k)`. This eliminates
         recurrent loops during training, making gradient computation fast and
         convex-like.
      2. Parallel (Closed-Loop) Deployment: After training, the learned weights
         from `y-hist` are transferred into a true recurrent feedback connection
         (`DNN.LW('narx-out', delay=[1, 2])`) so the network generates multi-step
         free-running predictions autonomously without true plant feedback.
    """
    print("\n=== Example 19: Series-Parallel to Parallel NARX (Hagan, Ch. 14) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate nonlinear damped oscillator plant data (Q=180 steps)
    Q = 180
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u = 0.7 * np.sin(2.0 * np.pi * t / 28.0) + 0.35 * \
        np.cos(2.0 * np.pi * t / 12.0)

    y = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y1 = y[k - 1] if k >= 1 else 0.0
        y2 = y[k - 2] if k >= 2 else 0.0
        u1 = u[k - 1] if k >= 1 else 0.0
        y[k] = (0.75 * y1 - 0.25 * y2 + 0.3 * u[k] +
                0.15 * u1) / (1.0 + y1 ** 2 + y2 ** 2)

    # Build delayed teacher-forced history matrix [y(k-1), y(k-2)]
    y_hist = np.zeros((Q, 2), dtype=DNN.M_DTYPE)
    for k in range(Q):
        y_hist[k, 0] = y[k - 1] if k >= 1 else 0.0
        y_hist[k, 1] = y[k - 2] if k >= 2 else 0.0

    # 2. Phase 1: Train Series-Parallel (Open-Loop) NARX
    sp_dnn = DNN(
        inputs=[
            DNN.IN('u', u.reshape(-1, 1)),
            DNN.IN('y-hist', y_hist)
        ],
        layers=[
            DNN.LAY(
                id='narx-hidden',
                cnn=[
                    DNN.LW('u', delay=[0, 1]),
                    DNN.LW('y-hist', delay=0)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='narx-out',
                cnn=[DNN.LW('narx-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(y.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    print("\n--- Phase 1: Open-Loop Series-Parallel Training (TA.NO.LM) ---")
    sp_dnn.train(TA.NO.LM(epoch=120, goal=1e-6),
                 prnt=True, showTrainGraph=False)

    # Extract trained open-loop weights
    W_u = np.copy(sp_dnn._layers[0]._cnn[0]._W)
    W_y = np.copy(sp_dnn._layers[0]._cnn[1]._W)
    b_hid = np.copy(sp_dnn._layers[0]._b)
    W_out = np.copy(sp_dnn._layers[1]._cnn[0]._W)
    b_out = np.copy(sp_dnn._layers[1]._b)

    # 3. Phase 2: Construct Closed-Loop Parallel NARX using transferred weights
    cl_dnn = DNN(
        inputs=[DNN.IN('u', u.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='narx-hidden',
                cnn=[
                    DNN.LW('u', delay=[0, 1], W=W_u),
                    DNN.LW('narx-out', delay=[1, 2], W=W_y)
                ],
                b=b_hid,
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='narx-out',
                cnn=[DNN.LW('narx-hidden', delay=0, W=W_out)],
                b=b_out,
                neuronN=1,
                target=DNN.TRG(y.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    cl_dnn.print('more')
    cl_dnn.view()

    # 4. Verify autonomous free-running closed-loop trajectory on unseen input
    u_test = 0.6 * np.cos(2.0 * np.pi * t / 20.0) - \
        0.25 * np.sin(2.0 * np.pi * t / 8.0)
    y_test = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        y1 = y_test[k - 1] if k >= 1 else 0.0
        y2 = y_test[k - 2] if k >= 2 else 0.0
        u1 = u_test[k - 1] if k >= 1 else 0.0
        y_test[k] = (0.75 * y1 - 0.25 * y2 + 0.3 * u_test[k] +
                     0.15 * u1) / (1.0 + y1 ** 2 + y2 ** 2)

    free_run_preds = cl_dnn.sim(
        u_test.reshape(-1, 1), prnt='', ret='full')[0].flatten()
    mse_free_run = np.mean((free_run_preds - y_test) ** 2)
    print(f"\nClosed-Loop Free-Running Generalization MSE: {mse_free_run:.6f}")

    cl_dnn.outTrgCorrGraph()


def ex_20_neural_state_observer():
    """
    Chapter 14 / 15: Dynamic Neural Observer (Soft Sensor / State Estimator).

    In many physical systems (e.g., robotics, chemical reactors, electric drives),
    internal state variables x2(k) (velocity, internal concentration) are unmeasured,
    while only control input u(k) and noisy position/output y(k) = x1(k) are
    available.

    Architecture:
      - A recurrent Luenberger-style neural observer takes `[u(k), y_meas(k)]`
        plus its own delayed hidden state (`delay=1`) to reconstruct the hidden
        unmeasured state velocity x2(k) across time.
    """
    print("\n=== Example 20: Recurrent Neural State Observer (Hagan, Ch. 14-15) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Simulate nonlinear pendulum / mass-spring-damper state-space plant
    #    x1(k+1) = x1(k) + dt * x2(k)
    #    x2(k+1) = x2(k) + dt * (-0.8 * sin(x1(k)) - 0.35 * x2(k) + u(k))
    Q = 180
    dt = 0.15
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    u = 0.9 * np.sin(2.0 * np.pi * t / 32.0) + 0.4 * \
        np.cos(2.0 * np.pi * t / 14.0)

    x1 = np.zeros(Q, dtype=DNN.M_DTYPE)  # Measured angle / position
    x2 = np.zeros(Q, dtype=DNN.M_DTYPE)  # Unmeasured angular velocity

    for k in range(Q - 1):
        x1[k + 1] = x1[k] + dt * x2[k]
        x2[k + 1] = x2[k] + dt * (-0.8 * np.sin(x1[k]) - 0.35 * x2[k] + u[k])

    # Add measurement noise to observed sensor y_meas(k) = x1(k) + noise
    y_meas = x1 + 0.02 * np.random.randn(Q).astype(DNN.M_DTYPE)

    # 2. Build Recurrent Neural Observer: inputs = [u(k), y_meas(k)], target = x2(k)
    observer = DNN(
        inputs=[
            DNN.IN('ctrl-u', u.reshape(-1, 1)),
            DNN.IN('meas-y', y_meas.reshape(-1, 1))
        ],
        layers=[
            DNN.LAY(
                id='obs-state',
                cnn=[
                    DNN.LW('ctrl-u', delay=[0, 1]),
                    DNN.LW('meas-y', delay=[0, 1]),
                    DNN.LW('obs-state', delay=1)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='vel-est',
                cnn=[DNN.LW('obs-state', delay=0)],
                neuronN=1,
                target=DNN.TRG(x2.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    observer.print('more')
    observer.view()

    # 3. Train observer via Levenberg-Marquardt (RTRL Jacobian)
    print("\n--- Training Recurrent State Observer with Levenberg-Marquardt ---")
    observer.train(TA.NO.LM(epoch=150, goal=1e-5),
                   prnt=True, showTrainGraph=False)

    est_x2 = observer.sim(prnt='', ret='full')[0].flatten()
    obs_mse = np.mean((est_x2 - x2) ** 2)
    print(f"\nUnmeasured State (Velocity x2) Estimation MSE: {obs_mse:.6f}")

    observer.outTrgCorrGraph()


def ex_21_neural_model_predictive_control():
    """
    Chapter 15: Neurocontrol — Neural Model Predictive Control (NN-MPC).

    Reproduces the NN-MPC concept from Hagan, Ch. 15:
      1. System Identification: Train a multi-step recurrent plant model to
         predict y(k) from u(k).
      2. Receding-Horizon Optimization: At each control step k, evaluate a
         candidate bank of control sequences over a prediction horizon N2=4
         using fast forward simulation, minimizing:
             J = sum_{j=1..N2} (y_ref(k+j) - y_hat(k+j))^2 + rho * (u(k) - u(k-1))^2
         and apply the optimal control action u*(k) to the true nonlinear plant.
    """
    print("\n=== Example 21: Neural Model Predictive Control (NN-MPC, Hagan Ch. 15) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Identify nonlinear CSTR / thermal plant:
    #    y(k) = 0.65 * y(k-1) + 0.45 * tanh(1.4 * u(k)) + 0.1 * u(k-1)
    Q_id = 160
    t_id = np.arange(Q_id, dtype=DNN.M_DTYPE)
    u_id = 0.85 * np.sin(2.0 * np.pi * t_id / 24.0) + \
        0.35 * np.cos(2.0 * np.pi * t_id / 9.0)
    y_id = np.zeros(Q_id, dtype=DNN.M_DTYPE)

    for k in range(Q_id):
        y1 = y_id[k - 1] if k >= 1 else 0.0
        u1 = u_id[k - 1] if k >= 1 else 0.0
        y_id[k] = 0.65 * y1 + 0.45 * np.tanh(1.4 * u_id[k]) + 0.1 * u1

    plant_model = DNN(
        inputs=[DNN.IN('u', u_id.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='mpc-hidden',
                cnn=[
                    DNN.LW('u', delay=[0, 1]),
                    DNN.LW('mpc-out', delay=1)
                ],
                neuronN=5,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='mpc-out',
                cnn=[DNN.LW('mpc-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(y_id.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    plant_model.print('more')
    plant_model.view()

    print("\n--- Stage 1: Identifying Plant Internal Model for MPC ---")
    plant_model.train(TA.NO.LM(epoch=120, goal=1e-6),
                      prnt=True, showTrainGraph=False)

    # 2. Stage 2: Run Receding-Horizon NN-MPC Closed-Loop Simulation
    Q_sim = 60
    horizon = 4
    rho = 0.05  # Control effort damping penalty
    u_candidates = np.linspace(-1.0, 1.0, 25, dtype=DNN.M_DTYPE)

    # Piecewise-constant setpoint reference trajectory
    y_ref = np.zeros(Q_sim + horizon, dtype=DNN.M_DTYPE)
    y_ref[10:25] = 0.65
    y_ref[25:42] = -0.50
    y_ref[42:] = 0.40

    y_plant = np.zeros(Q_sim, dtype=DNN.M_DTYPE)
    u_applied = np.zeros(Q_sim, dtype=DNN.M_DTYPE)

    # Maintain rolling history for plant model rollout
    u_hist = []
    for k in range(Q_sim):
        u_prev = u_applied[k - 1] if k >= 1 else 0.0
        best_cost = float('inf')
        best_u = 0.0

        # Evaluate candidate constant control moves over prediction horizon
        for u_cand in u_candidates:
            seq = np.array(u_hist + [u_cand] * horizon,
                           dtype=DNN.M_DTYPE).reshape(-1, 1)
            y_preds = plant_model.sim(seq, prnt='', ret='full')[0].flatten()
            future_preds = y_preds[-horizon:]
            future_refs = y_ref[k:k + horizon]

            track_err = np.sum((future_refs - future_preds) ** 2)
            move_pen = rho * ((u_cand - u_prev) ** 2)
            cost = track_err + move_pen

            if cost < best_cost:
                best_cost = cost
                best_u = float(u_cand)

        u_applied[k] = best_u
        u_hist.append(best_u)

        # Step the true physical nonlinear plant
        y1 = y_plant[k - 1] if k >= 1 else 0.0
        y_plant[k] = 0.65 * y1 + 0.45 * np.tanh(1.4 * best_u) + 0.1 * u_prev

    mpc_mse = np.mean((y_plant - y_ref[:Q_sim]) ** 2)
    print("\n--- Stage 2: Closed-Loop NN-MPC Tracking Complete ---")
    print(f"NN-MPC Setpoint Tracking MSE across {Q_sim} steps: {mpc_mse:.6f}")

    plant_model.outTrgCorrGraph()


def ex_22_adaptive_critic_value_iteration():
    """
    Chapter 15: Approximate Dynamic Programming — Adaptive Critic (Heuristic
      Dynamic Programming).

    Implements a neural Critic network (Hagan, Ch. 15) that learns the discounted
    cost-to-go (Bellman Value Function) J(x) for a nonlinear dynamical system
    under a stabilizing feedback law:
        J(x(k)) = U(x(k), u(k)) + gamma * J(x(k+1))
    where U(x, u) = x1^2 + 0.5 * x2^2 + 0.1 * u^2 is the single-step quadratic
    utility cost and gamma = 0.9 is the discount factor.

    Demonstrates iterative Bellman target updates (`dnn.updTRG`) across value-
    iteration sweeps using Levenberg-Marquardt (`TA.NO.LM`).
    """
    print("\n=== Example 22: Adaptive Critic Value Iteration (HDP, Hagan Ch. 15) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Sample 2D state space x = [x1, x2] in [-1.5, 1.5]^2 (Q=120 states)
    Q = 120
    X_curr = np.random.uniform(-1.5, 1.5, size=(Q, 2)).astype(DNN.M_DTYPE)

    # Nonlinear damped system dynamics under nominal feedback u(x) = -0.6*x1 - 0.4*x2
    u_curr = -0.6 * X_curr[:, 0] - 0.4 * X_curr[:, 1]
    X_next = np.zeros_like(X_curr)
    X_next[:, 0] = 0.8 * X_curr[:, 0] + 0.3 * X_curr[:, 1]
    X_next[:, 1] = -0.2 * np.sin(X_curr[:, 0]) + \
        0.7 * X_curr[:, 1] + 0.5 * u_curr

    # Single-step quadratic utility cost U(x(k), u(k))
    utility = (X_curr[:, 0] ** 2 + 0.5 * (X_curr[:, 1] **
               2) + 0.1 * (u_curr ** 2)).reshape(-1, 1)
    gamma = 0.90

    # 2. Build Neural Critic Network J_hat(x): 2 -> 8 (tansig) -> 1 (purelin)
    critic = DNN(
        inputs=[DNN.IN('state', X_curr)],
        layers=[
            DNN.LAY(
                id='critic-hidden',
                cnn=[DNN.LW('state', delay=0)],
                neuronN=8,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='cost-to-go',
                cnn=[DNN.LW('critic-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(utility),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    critic.print('more')
    critic.view()

    # 3. Fitted Value Iteration: iteratively update Bellman targets via `updTRG`
    print("\n--- Running Bellman Fitted Value Iteration (8 Sweeps) ---")
    for sweep in range(1, 9):
        # Predict discounted future cost-to-go J_hat(x(k+1))
        J_next = critic.sim(X_next, prnt='', ret='full')[0].reshape(-1, 1)
        bellman_target = utility + gamma * J_next

        # Update critic targets in-place and re-fit weights
        critic.updTRG(bellman_target)
        _, train_mse, _, _, _, _ = critic.train(
            TA.NO.LM(epoch=40, goal=1e-6), prnt=False, showTrainGraph=False
        )
        print(f"  Sweep {sweep:2d} | Bellman Residual MSE: {train_mse:.6e} | "
              f"Mean J(x): {np.mean(bellman_target):.4f}")

    # Verify boundary condition: at origin x =, cost-to-go J(0) should be ~ 0
    origin_cost = critic.sim(
        np.array([[0.0, 0.0]], dtype=DNN.M_DTYPE), prnt='')[0][0, 0]
    print(
        f"\nLearned Critic Value at Equilibrium Origin J([0, 0]): {origin_cost:.5f} (Expected: ~0.0)")

    critic.outTrgCorrGraph()


# --- --- --- local use:

# ex_01_apple_orange()
# ex_02_hamming_network()
# ex_03_hopfield_network()
# ex_04_perceptron_logic_gates()
# ex_05_multilayer_xor()
# ex_06_function_approximation()
# ex_07_adaline_noise_cancellation()
# ex_08_bayesian_regularization()
# ex_09_ftdnn_nonlinear_system_id()
# ex_10_elman_recurrent_sequence()
# ex_11_narx_nonlinear_autoregressive()
# ex_12_hagan_p14_2_network()
# ex_13_dtdnn_distributed_delay()
# ex_14_mimo_coupled_dynamic_system()
# ex_15_nonlinear_plant_reference_control()
# ex_16_pattern_recognition_digits()
# ex_17_chaotic_time_series_forecasting()
# ex_18_inverse_plant_control()
# ex_19_series_parallel_to_parallel_narx()
# ex_20_neural_state_observer()
# ex_21_neural_model_predictive_control()
# ex_22_adaptive_critic_value_iteration()
# exit()

# --- --- --- public:

if __name__ == "__main__":

    EXAMPLES = {
        "1":  ("Ch. 3  | Apple vs. Orange Perceptron", ex_01_apple_orange),
        "2":  ("Ch. 3  | Hamming Network (Competitive)", ex_02_hamming_network),
        "3":  ("Ch. 3  | Hopfield Associative Memory", ex_03_hopfield_network),
        "4":  ("Ch. 4  | Perceptron Logic Gates (AND/OR/NAND)", ex_04_perceptron_logic_gates),
        "5":  ("Ch. 11 | Multilayer XOR (Analytical)", ex_05_multilayer_xor),
        "6":  ("Ch. 11 | Function Approximation (Fig. 11.11)", ex_06_function_approximation),
        "7":  ("Ch. 10 | ADALINE Adaptive Noise Cancellation", ex_07_adaline_noise_cancellation),
        "8":  ("Ch. 13 | Bayesian Regularization (nnd13br)", ex_08_bayesian_regularization),
        "9":  ("Ch. 14 | Focused Time-Delay Network (FTDNN)", ex_09_ftdnn_nonlinear_system_id),
        "10": ("Ch. 14 | Elman Layer-Recurrent Network", ex_10_elman_recurrent_sequence),
        "11": ("Ch. 14 | Closed-Loop NARX Network", ex_11_narx_nonlinear_autoregressive),
        "12": ("Ch. 14 | Complex 10-Layer Network (Fig. P14.2)", ex_12_hagan_p14_2_network),
        "13": ("Ch. 14 | Distributed Time-Delay Network (DTDNN)", ex_13_dtdnn_distributed_delay),
        "14": ("Ch. 14 | MIMO Coupled Dynamic System", ex_14_mimo_coupled_dynamic_system),
        "15": ("Ch. 14 | Closed-Loop Neural Reference Control", ex_15_nonlinear_plant_reference_control),
        "16": ("Ch. 13 | Pattern Recognition & Confusion Matrix", ex_16_pattern_recognition_digits),
        "17": ("Ch. 14 | Chaotic Mackey-Glass Forecasting (QN)", ex_17_chaotic_time_series_forecasting),
        "18": ("Ch. 14 | Direct Inverse Plant Control", ex_18_inverse_plant_control),
        "19": ("Ch. 14 | Series-Parallel to Parallel NARX", ex_19_series_parallel_to_parallel_narx),
        "20": ("Ch. 14 | Recurrent Neural State Observer", ex_20_neural_state_observer),
        "21": ("Ch. 15 | Neural Model Predictive Control (NN-MPC)", ex_21_neural_model_predictive_control),
        "22": ("Ch. 15 | Adaptive Critic Value Iteration (HDP)", ex_22_adaptive_critic_value_iteration),
    }

    arg = sys.argv[1].lower() if len(sys.argv) > 1 else None

    if arg is None:
        print("\n=== Neural Network Design (Hagan) — Example Runner ===\n")
        for key, (title, _) in EXAMPLES.items():
            print(f"  [{key:>2}] {title}")
        print("  [all] Run all examples sequentially\n")
        arg = input("Select example number (or 'all'): ").strip().lower()

    if arg == "all":
        for _, fn in EXAMPLES.values():
            fn()
    elif arg in EXAMPLES:
        EXAMPLES[arg][1]()
    else:
        print(
            f"Unknown selection '{arg}'. Choose from: {', '.join(EXAMPLES.keys())}, or 'all'.")
