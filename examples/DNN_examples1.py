"""
DNN Easy Starter Examples

======================================================

Very simple, everyday classification examples built with `DNN` —
designed for beginners taking their first steps with neural networks.

Curriculum & Example Index:

    - ex_01_iris_flowers()                    Classify 3 Iris flower species from
                                              petal & sepal measurements.
    - ex_02_dry_beans()                       Sort 7 types of dry beans by shape
                                              and size 
    - ex_03_handwritten_digits()              Recognize 8x8 handwritten digits (0-9)
                                              with ASCII console preview.
    - ex_04_letter_recognition()              Classify 26 capital English letters (A-Z)
                                              from 16 statistical image features.
    - ex_05_complex_curve_fit()               Approximate a noisy multi-frequency
                                              damped wave (nonlinear regression).
    - ex_06_dynamic_plant()                   Identify a nonlinear dynamic system
                                              using recurrent & tapped delays.

Usage:
    Run any individual example function directly or execute the module:
        $ python DNN_easy_ex.py [1|2|3|...|all]
"""

import numpy as np
from DNN import DNN, TF, TA
from DNN_D import fetchUCIDataSet
import sys


def ex_01_iris_flowers():
    """
    Easy Example 01: Iris Flower Species Classification.

    Given 4 simple measurements of a flower in centimeters (sepal length,
    sepal width, petal length, petal width), the network learns to tell
    3 iris species apart.

    Dataset (`DNN_D.fetchUCIDataSet`):
      - Samples (`Q`): 150 flowers (50 per species)
      - Inputs (`X-size = 4`): 4 flower measurements
      - Targets (`T-size = 3`): Setosa, Versicolor, Virginica
    """
    print("\n=== Easy 01: Iris Flower Classification (UCI id=53) ===")

    # set an integer (e.g., 46) for reproducible results,
    # or None for random weights every run
    seed = 46
    #

    # 1. Load Iris flower dataset (id=53)
    X, T, flower_names = fetchUCIDataSet(
        id=53, name="iris", norm=True, oneHot=True, seed=seed)
    flower_names = [f.split('-')[1] for f in flower_names]

    # 2. Build a tiny [ 4 -> 6 -> 3 ] network
    dnn = DNN(
        inputs=[DNN.IN('flower-size', X)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('flower-size')],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='species',
                cnn=[DNN.LW('hidden')],
                neuronN=3,
                target=DNN.TRG(T),
                tf=TF.softmax
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    # 3. Info
    dnn.view()
    dnn.print('short')

    # 4. Train
    dnn.train(TA.SGD.RBP(epoch=100, goal=1e-4, max_fail=10),
              prnt=True, showTrainGraph=True)

    # 5. Show plots
    dnn.confusionGraph(flower_names)
    dnn.outTrgCorrGraph('test', style='dot', classNames=flower_names)


def ex_02_dry_beans():
    """
    Easy Example 02: Dry Bean Variety Sorting.

    Uses 16 geometric shape measurements (area, perimeter, roundness, etc.)
    to sort beans into 7 varieties. Shuffles first and takes 1000 random
    samples so all 7 bean varieties are represented.

    Dataset (`DNN_D.fetchUCIDataSet`):
      - Samples (`Q`): 13,611 -> 1000
      - Inputs (`X-size = 16`): 16 geometric measurements
      - Targets (`T-size = 7`): 7 bean varieties
    """
    print("\n=== Easy 02: Dry Bean Sorting (UCI id=602) ===")

    seed = 47
    
    X, T, bean_names = fetchUCIDataSet(id=602, name="dry_bean",
                                       size=1000,
                                       norm='col',  # [imp]
                                       oneHot=True,
                                       seed=seed
                                       )
    bean_names = [b.lower() for b in bean_names]

    # [ 16 -> 14 -> 7 ]
    dnn = DNN(
        inputs=[DNN.IN('bean-shape', X)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('bean-shape')],
                neuronN=14,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='bean-type',
                cnn=[DNN.LW('hidden')],
                neuronN=7,
                target=DNN.TRG(T),
                tf=TF.softmax
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    dnn.view()
    dnn.print()

    dnn.train(TA.CGM.SCG(epoch=100, goal=1e-2, max_fail=25),
              prnt=True, showTrainGraph=True)

    dnn.confusionGraph(bean_names)
    dnn.outTrgCorrGraph('test', classNames=bean_names)


def ex_03_handwritten_digits():
    """
    Easy Example 03: Handwritten Digit Recognition (0-9).

    Recognizes 8x8 grayscale images of handwritten digits (64 pixel values)

    Dataset (`DNN_D.fetchUCIDataSet`):
      - Samples (`Q`): 5,620 -> 1000
      - Inputs (`X-size = 64`): 8x8 pixel grid flattened to 64 values
      - Targets (`T-size = 10`): Digits '0' through '9'
    """
    print("\n=== Easy 03: Handwritten Digit Recognition (UCI id=80) ===")

    seed = 42

    X, T, digit_names = fetchUCIDataSet(
        id=80, name="digits", size=1000, norm=True, oneHot=True, seed=seed)
    digit_names = [str(d) for d in digit_names]

    # [ 64 -> 45 -> 20 -> 10 ]
    dnn = DNN(
        inputs=[DNN.IN('pixels', X)],
        layers=[
            DNN.LAY(
                id='hidden1',
                cnn=[DNN.LW('pixels')],
                neuronN=45,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='hidden2',
                cnn=[DNN.LW('hidden1')],
                neuronN=20,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='digit',
                cnn=[DNN.LW('hidden2')],
                neuronN=10,
                target=DNN.TRG(T),
                tf=TF.softmax
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    dnn.view()
    dnn.print()

    dnn.train(TA.CGM.SCG(epoch=100, goal=1e-5, max_fail=15),
              prnt=True, showTrainGraph=True)

    dnn.confusionGraph(classNames=digit_names)
    dnn.patternGraph(inp='test', imgShape=(8, 8),
                     classNames=digit_names, maxSamples=15)


def ex_04_letter_recognition():
    """
    Easy Example 04: English Letter Recognition (A-Z).

    Classifies 26 capital English letters from 16 geometric and statistical
    image features (bounding box position, pixel counts, edge counts, etc.).

    Dataset (`DNN_D.fetchUCIDataSet`):
      - Samples (`Q`): 20,000 -> 2500
      - Inputs (`X-size = 16`): 16 statistical image features
      - Targets (`T-size = 26`): Capital letters 'A' through 'Z'
    """
    print("\n=== Easy 04: Letter Recognition (UCI id=59) ===")

    seed = 42

    X, T, letter_names = fetchUCIDataSet(
        id=59, name="letter", size=2500, norm='mapminmax', oneHot=True, seed=seed)
    letter_names = [str(ch) for ch in letter_names]

    # [ 16 -> 80 -> 26 ]
    dnn = DNN(
        inputs=[DNN.IN('letter-features', X)],
        layers=[
            DNN.LAY(
                id='hidden',
                cnn=[DNN.LW('letter-features')],
                neuronN=80,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='letter',
                cnn=[DNN.LW('hidden')],
                neuronN=26,
                target=DNN.TRG(T),
                tf=TF.softmax
            )
        ],
        dataDivRat=[0.80, 0.10, 0.10],
        seed=seed
    )

    dnn.view()
    dnn.print()

    dnn.train(TA.CGM.SCG(epoch=150, goal=1e-4, max_fail=20),
              prnt=True, showTrainGraph=True)

    dnn.confusionGraph(classNames=letter_names)
    dnn.patternGraph(inp='test', imgShape=None,
                     classNames=letter_names, onlyErrors=True)


def ex_05_complex_curve_fit():
    """
    Easy Example 05: Complex Nonlinear Curve Fitting (Function Approximation).

    Approximates a composite multi-frequency damped wave:
        y(x) = sin(2x) + 0.5 * cos(5x) + 0.3 * sin(9x) * exp(-0.15 * x^2)
    on x in [-3, 3] with small Gaussian measurement noise.

    """
    print("\n=== Easy 06: Complex Nonlinear Curve Fitting ===")

    seed = 46
    rng = np.random.default_rng(seed)

    # Generate dense 1D curve samples on [-3, 3]
    # (kept ordered for smooth plotting)
    Q = 300
    x_raw = np.linspace(-3.0, 3.0, Q).reshape(-1, 1)
    y_clean = (
        np.sin(2.0 * x_raw)
        + 0.5 * np.cos(5.0 * x_raw)
        + 0.3 * np.sin(9.0 * x_raw) * np.exp(-0.15 * x_raw ** 2)
    )
    y_noisy = y_clean + rng.normal(0.0, 0.04, size=y_clean.shape)

    # Normalize inputs to [-1, 1] (`mapminmax` style)
    X = x_raw / 3.0
    T = y_noisy

    # [ 1 -> 32 -> 16 -> 1 ] deep curve-fitting network
    dnn = DNN(
        inputs=[DNN.IN('x', X)],
        layers=[
            DNN.LAY(
                id='hidden1',
                cnn=[DNN.LW('x')],
                neuronN=32,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='hidden2',
                cnn=[DNN.LW('hidden1')],
                neuronN=16,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='y-fit',
                cnn=[DNN.LW('hidden2')],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    # 3. Info
    dnn.view()
    dnn.print()

    dnn.train(TA.NO.QN(epoch=250, goal=1e-5, max_fail=15),
              prnt=True, showTrainGraph=True)

    # 5. Evaluate & show regression + curve-fit graphs
    dnn.regressionGraph()
    dnn.outTrgCorrGraph('full', style='line', classNames=['f(x)'])


def ex_06_dynamic_plant():
    """
    Easy Example 06: Nonlinear Dynamic System Identification.

    Models a nonlinear dynamic plant with internal state memory:
        y(t) = 0.5*y(t-1) - 0.1*y(t-2) + 0.4*tanh(u(t-1) + 0.8*u(t-2)) + 0.15*u(t-1)*y(t-1)
    over 400 noisy time steps using a recurrent network with tapped delay lines on
    both the input (`IW`) and hidden state (`LW`), trained with Levenberg-Marquardt
    (`TA.NO.LM` + `RTRL`), then cloned to verify generalization on an unseen test wave.

    Dataset (synthetic sequence):
      - Samples (`Q`): 400 noisy sequential time steps (train) + 300 clean steps (test)
      - Inputs (`X-size = 1`): Multi-frequency excitation signal u(t)
      - Targets (`T-size = 1`): Plant output response y(t)
    """
    print("\n=== Easy 06: Nonlinear Dynamic System Identification ===")

    seed = 39
    rng = np.random.default_rng(seed)

    def simulate_plant(u_seq):
        y_seq = np.zeros(len(u_seq))
        for k in range(2, len(u_seq)):
            y_seq[k] = (
                0.5 * y_seq[k - 1]
                - 0.1 * y_seq[k - 2]
                + 0.4 * np.tanh(u_seq[k - 1] + 0.8 * u_seq[k - 2])
                + 0.15 * u_seq[k - 1] * y_seq[k - 1]
            )
        return y_seq

    # 1. Generate 400 noisy training time-steps of the nonlinear dynamic plant
    Q = 400
    t = np.arange(Q)
    u = 0.6 * np.sin(0.08 * t) + 0.4 * np.cos(0.21 * t) + 0.2 * np.sin(0.47 * t)
    y_clean = simulate_plant(u)
    y_noisy = y_clean + rng.normal(0.0, 0.02, size=y_clean.shape)

    X = u.reshape(-1, 1)
    T = y_noisy.reshape(-1, 1)

    # 2. Build a [ 1 (d:1,2) -> 8 (rec d:1,2) -> 1 ] dynamic recurrent network
    dnn = DNN(
        inputs=[DNN.IN('u', X)],
        layers=[
            DNN.LAY(
                id='state',
                cnn=[
                    DNN.LW('u', delay=[1, 2]),
                    DNN.LW('state', delay=[1, 2])
                ],
                neuronN=8,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='y-hat',
                cnn=[DNN.LW('state')],
                neuronN=1,
                target=DNN.TRG(T),
                tf=TF.purelin
            )
        ],
        dataDivRat=None,  # Keep full time-series order intact
        seed=seed
    )

    # 3. Inspect & train with Levenberg-Marquardt (uses RTRL for dynamic Jacobian)
    dnn.view()
    dnn.print()
    dnn.train(TA.NO.LM(epoch=80, goal=1e-4), prnt=True, showTrainGraph=True)
    dnn.regressionGraph()
    dnn.outTrgCorrGraph('full', style='line', classNames=['y(t)'])

    # 4. Clone trained network and test generalization on an unseen excitation 
    #    sequence
    t_test = np.arange(300)
    u_test = 0.5 * np.cos(0.13 * t_test) - 0.3 * np.sin(0.31 * t_test)
    y_test = simulate_plant(u_test)

    dnn_test = dnn.clone()
    dnn_test.updIN(u_test.reshape(-1, 1))
    dnn_test.updTRG(y_test.reshape(-1, 1))

    # 5. Show out-of-sample generalization plots
    dnn_test.regressionGraph()
    dnn_test.outTrgCorrGraph('full', style='line', 
                             classNames=['y(t) ( unseen data test )'])


# --- --- --- local use:

# ex_01_iris_flowers()
# ex_02_dry_beans()
# ex_03_handwritten_digits()
# ex_04_letter_recognition()
# ex_05_complex_curve_fit()
# ex_06_dynamic_plant()
# exit()


# --- --- --- public:

if __name__ == "__main__":

    EXAMPLES = {
        "1": ("Iris Flower Classification", ex_01_iris_flowers),
        "2": ("Dry Bean Variety Sorting", ex_02_dry_beans),
        "3": ("Handwritten Digits (8x8)", ex_03_handwritten_digits),
        "4": ("Letter Recognition (A-Z)", ex_04_letter_recognition),
        "5": ("Complex Nonlinear Curve Fitting", ex_05_complex_curve_fit),
        "6": ("Nonlinear Dynamic System Identification", ex_06_dynamic_plant),
    }

    arg = sys.argv[1].lower() if len(sys.argv) > 1 else None

    if arg is None:
        print("\n=== DNN Easy Starter Examples — Example Runner ===\n")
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
