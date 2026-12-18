<p align="center">
  <img src="assets/DNN.jpg" alt="DNN Logo" width="180" />
</p>

# DNN — Dynamic Neural Network

A Python framework for static and dynamic neural networks, built from scratch while reading **Martin T. Hagan, Howard B. Demuth, Mark H. Beale, and Orlando De Jesús, *Neural Network Design* (2nd Edition)**.

## About This Project

I started writing this library while studying Neural Network Design. Instead of just reading the equations or relying on black-box libraries, I wanted to code every chapter myself—from basic perceptrons to recurrent networks, tapped delay lines, and second-order optimizers.

Because this is a math-focused learning project implemented in pure Python and NumPy (stepping sample-by-sample without C++/GPU acceleration), training is very slow—especially on larger datasets. The code is written deliberately for mathematical transparency and step-by-step debugging rather than practical speed or production workloads.

* **Easy to Inspect:** Print full weight matrices, biases, and delay taps with `dnn.print('more')`, check dynamic layer sets (`X`, `U`, `SO`, `BPO`) with `TA.DRV.prntStates(dnn)`, or drop a breakpoint inside the training loop to watch sensitivities propagate step by step.
* **Gradient Verification (`testDrv`):** Compares analytical derivatives from `RTRL`, `BPTT`, and the network `Jacobian` directly against central finite-difference numerical gradients.
* **Plots & MATLAB Compatibility:** Includes a network architecture viewer (`dnn.view()`), training/regression/confusion plots, and support for importing and exporting networks from MATLAB's Neural Network Toolbox (`DNN.MATLAB`).

## Who This Is For

If you are just getting into neural networks or reading *Neural Network Design* right now, this repo is meant to be a practical companion to the book:

* **Follow Along With *NND*:** Every layer, sensitivity vector, and training algorithm matches the book's notation and math so you can see how the formulas work in code.
* **No MATLAB Required:** Run the book's exercises and compare training curves, Jacobians, and confusion matrices in plain Python and NumPy.
* **Step Through the Math:** Set breakpoints and inspect intermediate values instead of guessing what an autograd engine is doing behind the scenes.

## Implemented Training Algorithms (`TA`)

### Derivative Engines (`TA.DRV`)
* **`RTRL` (Real-Time Recurrent Learning):** Forward-in-time sensitivity accumulation ($\partial a(t) / \partial x$) for recurrent networks and tapped delays, plus full output `Jacobian` calculation.
* **`BPTT` (Backpropagation-Through-Time):** Runs sequences forward in time and propagates sensitivities backward ($\partial F / \partial a(t) $) to compute gradients.

### Standard Gradient Descent (`TA.SGD`)
* **`BGD` (Basic Gradient Descent):** Updates weights directly along the negative performance gradient.
* **`GDM` (Gradient Descent with Momentum):** Adds a momentum constant ($\gamma$) to smooth out oscillations and help move past shallow local minima.
* **`GDMA` (Gradient Descent with Momentum & Adaptive Learning Rate):** Adjusts the learning rate ($\alpha$) up or down based on error changes (supports both $\gamma = 0$ and momentum-combined modes).
* **`RBP` (Resilient Backpropagation):** Updates weights using only the sign of the derivative ($+$ or $-$), ignoring gradient magnitude—useful for sigmoid-heavy networks.

### Numerical Optimization (`TA.NO`)
* **`LM` (Levenberg-Marquardt):** Nonlinear least-squares optimizer that shifts between Gauss-Newton ($\mu \to 0$) and steepest descent ($\mu \to \infty$).
* **`BR` (Bayesian Regularization):** Uses Levenberg-Marquardt to minimize a mix of squared errors and squared weights ($F = \alpha E_w + \beta E_d$), reducing overfitting on small or noisy datasets.
* **`QN` (BFGS Quasi-Newton):** Approximates the inverse Hessian iteratively using gradient differences and line search.

### Conjugate Gradient Methods (`TA.CGM`)
* **`SCG` (Scaled Conjugate Gradient):** Second-order conjugate gradient optimizer that scales step sizes automatically without line searches.
* **`PBR` (Powell-Beale Restarts):** Conjugate gradient with automatic direction restarts based on gradient orthogonality.
* **`FRU` (Fletcher-Reeves Updates):** Conjugate gradient using the Fletcher-Reeves update rule.
* **`PRU` (Polak-Ribière Updates):** Conjugate gradient using the Polak-Ribière update rule.

<br>

## Setup & Installation

Clone the repository and install the package in editable mode (`-e`) so all examples and tests can import `DNN` directly from any IDE or terminal:

```bash
git clone https://github.com/dimonpokemon81/DNN.git
cd DNN
pip install -e .
```

## Examples

### 🌸 Iris Flower Classification

The example below trains a small `[ 4 -> 6 -> 3 ]` feedforward classifier on the UCI Iris Flowers dataset (150 samples). Given 4 flower measurements (sepal length, sepal width, petal length, and petal width), the network learns to distinguish between 3 iris species (Setosa, Versicolor, and Virginica) using Resilient Backpropagation (`TA.SGD.RBP`).

```python
from DNN import DNN, TF, TA
from DNN_D import fetchUCIDataSet

# 1. Load & normalize the Iris dataset (id=53: 150 samples, 4 features, 3 classes)
X, T, flower_names = fetchUCIDataSet(id=53, name="iris", norm=True, 
                                     oneHot=True, seed=46)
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
    seed=46
)

# 3. Inspect, train, and visualize
dnn.view()
dnn.print()
dnn.train(TA.SGD.RBP(epoch=100, goal=1e-4, max_fail=10),
              prnt=True, showTrainGraph=True)
dnn.confusionGraph(flower_names)
dnn.outTrgCorrGraph('test', style='dot', classNames=flower_names)
```

<img src="assets/ex1-1.svg" alt="Image 1" style="" />
<img src="assets/ex1-2.svg" alt="Image 2" style="" />

### Output figures (from left to right):

* **Network Architecture (`dnn.view()`):** Interactive block diagram of the `[ 4 -> 6 -> 3 ]` network showing input dimensions (`4x150`), delay blocks (`DI`, `DL`), weight matrices (`IW`, `LW`), bias vectors (`B`), and transfer functions (`tansig`, `softmax`) in *Neural Network Design* notation.
* **Training Curves (`showTrainGraph=True`):** Tracks Mean Squared Error (`sqE`, `test`, `valid`) and gradient norm (`G`) across epochs, marking the best validation checkpoint (`epoch 61`) before early stopping (`STT_VALID`).
* **Console Summary (`dnn.print()` & `dnn.train()`):** Displays the layer topology, training hyperparameters, live progress bar, final split errors, and elapsed runtime (`~1.59s`).
* **Confusion Matrix (`dnn.confusionGraph()`):** Per-class classification counts, precision/recall summaries (`Σ`), and overall accuracy across `train` (`98.11%`), `test` (`100.00%`), `valid` (`100.00%`), and `full` (`98.67%`) splits.
  * **Diagonal cells (green):** Correct predictions (`count` and `%` of total split samples `Q`).
  * **Off-diagonal cells (red):** Misclassifications (`count` and `%` of total split samples `Q`).
  * **Right summary column (`Σ`):** Precision (`%` correct / `%` error per predicted class).
  * **Bottom summary row (`Σ`):** Recall (`%` correct / `%` error per target class).
  * **Bottom-right cell:** Overall accuracy (`%`) and error rate (`%`).

* **3D Output vs. Target Correlation (`dnn.outTrgCorrGraph()`):** Plots predicted class probabilities (`red`) against one-hot target corners (`blue`) in 3D species space (`setosa`, `versicolor`, `virginica`) for the test set.

### 🔢 Handwritten Digit Recognition

The example below trains a `[ 64 -> 45 -> 20 -> 10 ]` feedforward classifier on 1,000 samples from the UCI Optical Recognition of Handwritten Digits dataset (id=80). Given 64 flattened pixel intensities representing an 8x8 grayscale digit image, the network learns to recognize digits `0` through `9` using Scaled Conjugate Gradient (`TA.CGM.SCG`).

```python
from DNN import DNN, TF, TA
from DNN_D import fetchUCIDataSet

# 1. Load & normalize the UCI Digits dataset (id=80: 1000 samples, 64 pixels, 10 classes)
X, T, digit_names = fetchUCIDataSet(id=80, name="digits", size=1000,
                                    norm=True, oneHot=True, seed=42)
digit_names = [str(d) for d in digit_names]

# 2. Build a [ 64 -> 45 -> 20 -> 10 ] classifier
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
    seed=42
)

# 3. Inspect, train, and visualize
dnn.view()
dnn.print()
dnn.train(TA.CGM.SCG(epoch=100, goal=1e-5, max_fail=15),
          prnt=True, showTrainGraph=True)
dnn.confusionGraph(classNames=digit_names)
dnn.patternGraph(inp='test', imgShape=(8, 8),
                 classNames=digit_names, maxSamples=15)
```

<img src="assets/ex2-1.svg" alt="Image 2-1" style="" />
<img src="assets/ex2-2.svg" alt="Image 2-2" style="" />

### Output figures (last):

* **Pattern Recognition Grid (`dnn.patternGraph()`):** Renders a grid of `8x8` grayscale test digits titled with `P:<pred> (<conf>%) | T:<target>` (highlighted in green when `P == T`, red otherwise):
  * **`P`:** Predicted class label.
  * **`<conf>%`:** Model confidence (maximum output probability as a percentage).
  * **`T`:** Ground-truth target class label.

### 📈 Nonlinear Curve Fitting (Function Approximation)

The example below trains a `[ 1 -> 32 -> 16 -> 1 ]` feedforward network to approximate a composite multi-frequency damped wave ($y(x) = \sin(2x) + 0.5\cos(5x) + 0.3\sin(9x)e^{-0.15x^2}$) across 300 noisy samples on $x \in [-3, 3]$. Using BFGS Quasi-Newton (`TA.NO.QN`) with `tansig` hidden layers and a linear (`TF.purelin`) output layer, it evaluates the fit across splits via `dnn.regressionGraph()` and overlays the predicted curve against the noisy target wave (`dnn.outTrgCorrGraph()`):

```python
import numpy as np
from DNN import DNN, TF, TA

seed = 46
rng = np.random.default_rng(seed)

# 1. Generate 300 noisy samples of a composite damped wave on [-3, 3]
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

# 2. Build a [ 1 -> 32 -> 16 -> 1 ] curve-fitting network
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

# 3. Inspect, train, and visualize
dnn.view()
dnn.print()
dnn.train(TA.NO.QN(epoch=250, goal=1e-5, max_fail=15),
          prnt=True, showTrainGraph=True)
dnn.regressionGraph()
dnn.outTrgCorrGraph('full', style='line', classNames=['f(x)'])
```

<img src="assets/ex3-1.svg" alt="Image 3-1" style="" />
<img src="assets/ex3-2.svg" alt="Image 3-2" style="" />

#### Output figures (last two):

* **Regression Graph (`dnn.regressionGraph()`):** MATLAB `plotregression`-style subplots across `train`, `test`, `valid`, and `full` splits comparing network outputs (`a`) against targets (`t`):
  * **Scatter circles (`out`):** Individual `(t, a)` target-vs-output data points.
  * **Dashed diagonal (`a = t`):** Ideal `1:1` reference line representing a perfect prediction.
  * **Solid colored line (`fit`):** Ordinary least-squares linear fit `a = k*t + b` (equation shown along the right border).
  * **`R` value (bottom center):** Pearson correlation coefficient between `t` and `a` (`R = 1.0` indicates a perfect positive linear match).
* **Output vs. Target Correlation (`dnn.outTrgCorrGraph()`):** Overlays the predicted continuous curve (`out`) against the noisy target wave (`trg`) and sample-by-sample error (`e`) across all 300 points.

### 🔄 Nonlinear Dynamic System Identification (Recurrent + Tapped Delays)

The example below demonstrates **DNN**'s dynamic capabilities—tapped delay lines (`delay=`), recurrent feedback loops, and forward-in-time sensitivity propagation (`RTRL`)—by modeling a nonlinear dynamic plant with internal state memory: $(y(t) = 0.5y(t-1) - 0.1y(t-2) + 0.4\tanh(u(t-1) + 0.8u(t-2)) + 0.15u(t-1)y(t-1))$ over 400 time steps corrupted with Gaussian measurement noise (σ = 0.02). Using a `[ 1 (d:1,2) -> 8 (rec d:1,2) -> 1 ]` recurrent architecture trained with Levenberg-Marquardt (`TA.NO.LM`), it evaluates the fit on the noisy training signal, and clones the trained network (`dnn.clone()`) to verify noise-free generalization on an unseen 300-step excitation wave.


```python
import numpy as np
from DNN import DNN, TF, TA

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
                DNN.LW('state', delay=[1, 2]) # (rec)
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

# 4. Clone trained network and test generalization on an unseen excitation sequence
t_test = np.arange(300)
u_test = 0.5 * np.cos(0.13 * t_test) - 0.3 * np.sin(0.31 * t_test)
y_test = simulate_plant(u_test)

dnn_test = dnn.clone()
dnn_test.updIN(u_test.reshape(-1, 1))
dnn_test.updTRG(y_test.reshape(-1, 1))

# 5. Show out-of-sample generalization plots
dnn_test.regressionGraph()
dnn_test.outTrgCorrGraph('full', style='line', classNames=['y(t) ( unseen data test )'])
```

<img src="assets/ex4-1.svg" alt="Image 4-1" style="" />
<img src="assets/ex4-2.svg" alt="Image 4-2" style="" />

#### Unseen data:

<img src="assets/ex4-3.svg" alt="Image 4-3" style="" />

#### Output figures (last two):

* **Unseen Data Generalization (`dnn_test.regressionGraph()` & `dnn_test.outTrgCorrGraph()`):** When evaluated on the unseen 300-step excitation sequence, correlation improves to **`R = 0.999636`** (`fit: a = 1.001*t`, `esum: 0.065414`)—confirming the network learned the true system equation without overfitting, with only a brief initial transient during the first ~15 steps as the recurrent delay states warm up from zero.

<br>

### ⚖️ MATLAB R2017b Benchmark & Gradient Verification (Hagan Fig. P14.2)

To validate mathematical parity against MATLAB's Neural Network Toolbox, this benchmark tests a **10-layer multi-branch dynamic network** (based on *Neural Network Design*, Figure P14.2) featuring recurrent self-loops, multi-tap delays (`delay=`), skip connections, and branching paths across 120 time steps.

<img src="assets/big_net.jpg" alt="Image 0" style="" />

<br>

Starting from identical random weights and biases exported from MATLAB R2017b (`DNN.MATLAB()`), both frameworks train for 100 epochs using Levenberg-Marquardt (`trainlm` / `TA.NO.LM`), followed by a full derivative cross-check (`TA.DRV.testDrv(dnn)`) comparing `RTRL`, `BPTT`, the output `Jacobian`, and central finite-difference numerical gradients:

```python
import scipy.io as sio
from DNN import DNN, TA

# 1. Load exact input P (3 x 120 -> 120 x 3) and target T (1 x 120 -> 120 x 1) from MATLAB
mat = sio.loadmat("p14_2_data.mat")
P = mat['P'].T.astype(DNN.M_DTYPE)
T = mat['T'].T.astype(DNN.M_DTYPE)

# 2. Import initial network weights, biases, and delays from MATLAB export
dnn = DNN.MATLAB("p14_2_init.txt", inps=[P], trg=[T])
dnn.print('more')

# 3. Train with Levenberg-Marquardt matching MATLAB's trainlm defaults
dnn.train(
    TA.NO.LM(epoch=100, goal=1e-14),
    prnt=True,
    showTrainGraph=True
)

# 4. Plot output vs. target correlation and regression fit
dnn.outTrgCorrGraph()
dnn.regressionGraph()

# 5. Cross-verify RTRL, BPTT, Jacobian, and Central Finite-Difference gradients
TA.DRV.testDrv(dnn)

```

#### MATLAB R2017b vs. Python `DNN` Results (Epoch 100)

| Metric | MATLAB R2017b (`trainlm` + `bttderiv`) | Python `DNN` (`TA.NO.LM` + `RTRL.jacob`) |
| :--- | :--- | :--- |
| **Final Training MSE** | `3.2249e-05` (`0.00003225`) | `3.22485571e-05` |
| **Final Gradient Norm** | `0.0083485` | `0.00834847` |
| **Final Damping Factor (`μ`)** | `1e-05` | `1e-05` |
| **Stop Criterion** | `Epoch 100` | `STT_EPOCH` (`100`) |

#### DNN:
<img src="assets/b-1.svg" alt="Image 1" style="" />

#### MATLAB:
<img src="assets/b-2.svg" alt="Image 1" style="" />


#### Analytical & Numerical Derivative Verification (`TA.DRV.testDrv`)

```text
--- --- --- --- [ TA.DRV - gradient / jacobian check ]

Max diff |RTRL.gWb - BPTT.gWb|:  4.336809e-18
Max diff |RTRL.gWb - J_grad|:    1.301043e-18
Max diff |BPTT.gWb - J_grad|:    3.469447e-18
Max diff |BPTT.gWb - Num_grad|:  3.299680e-12

--- --- --- ---
```

This check confirms that `RTRL`, `BPTT`, and the `Jacobian` engine all compute accurate gradients across complex delayed and branching paths:

* **`RTRL` vs. `BPTT` (`4.34e-18`):** Forward and backward gradient engines match to machine precision.
* **`Jacobian` vs. `RTRL` & `BPTT` (`≤ 3.47e-18`):** Gradients derived from the output Jacobian match both direct gradient engines.
* **Analytical vs. Numerical (`3.30e-12`):** Analytical derivatives match finite-difference numerical checks (`± 10⁻⁷`).


<br>

## Author & License

* **Author:** Pisekov Dmitriy
* **GitHub:** https://github.com/dimonpokemon81/DNN

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details. If you use this code in your project, research, or studies, please keep the copyright notice and link back to this repository.

