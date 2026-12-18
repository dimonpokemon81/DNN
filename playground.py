
"""
Nonlinear Dynamic System Identification
========================================================

# For more examples, browse to the `examples/` folder.

Models a nonlinear dynamic plant with internal state memory:
    y(t) = 0.5*y(t-1) - 0.1*y(t-2) + 0.4*tanh(u(t-1) + 0.8*u(t-2)) + 0.15*u(t-1)*y(t-1)

What this script demonstrates:
  - Tapped delay lines on inputs (`delay=[1, 2]`) and recurrent hidden-state feedback
  - Second-order training via Levenberg-Marquardt (`TA.NO.LM` + `RTRL` Jacobian)
  - Network architecture visualization (`dnn.view()`) and live training curves
  - Cloning the trained network (`dnn.clone()`) to test generalization on unseen data
"""

from DNN import DNN, TF, TA, np


def simulate_plant(u_seq):
    """Nonlinear dynamic system with state memory: y(t) depends on past y and u."""
    y_seq = np.zeros(len(u_seq))
    for k in range(2, len(u_seq)):
        y_seq[k] = (
            0.5 * y_seq[k - 1]
            - 0.1 * y_seq[k - 2]
            + 0.4 * np.tanh(u_seq[k - 1] + 0.8 * u_seq[k - 2])
            + 0.15 * u_seq[k - 1] * y_seq[k - 1]
        )
    return y_seq


# 1. Generate 400 noisy training time-steps
seed = 39
rng = np.random.default_rng(seed)

t = np.arange(400)
u = 0.6 * np.sin(0.08 * t) + 0.4 * np.cos(0.21 * t) + 0.2 * np.sin(0.47 * t)
y_clean = simulate_plant(u)
y_noisy = y_clean + rng.normal(0.0, 0.02, size=y_clean.shape)

# 2. Build a [ 1 (d:1,2) -> 8 (rec d:1,2) -> 1 ] dynamic recurrent network
dnn = DNN(
    inputs=[DNN.IN('u', u.reshape(-1, 1))],
    layers=[
        DNN.LAY(
            id='state',
            cnn=[
                DNN.LW('u', delay=[1, 2]),      # Tapped delay line on input
                DNN.LW('state', delay=[1, 2])   # Recurrent feedback loop
            ],
            neuronN=8,
            tf=TF.tansig
        ),
        DNN.LAY(
            id='y-hat',
            cnn=[DNN.LW('state')],
            neuronN=1,
            target=DNN.TRG(y_noisy.reshape(-1, 1)),
            tf=TF.purelin
        )
    ],
    seed=seed
)

# 3. Inspect architecture & train with Levenberg-Marquardt (RTRL Jacobian)
dnn.view()
dnn.print()
dnn.train(TA.NO.LM(epoch=80, goal=1e-4), prnt=True, showTrainGraph=True)

# 4. Test generalization on an unseen excitation sequence
t_test = np.arange(300)
u_test = 0.5 * np.cos(0.13 * t_test) - 0.3 * np.sin(0.31 * t_test)
y_test = simulate_plant(u_test)

dnn_test = dnn.clone()
dnn_test.updIN(u_test.reshape(-1, 1))
dnn_test.updTRG(y_test.reshape(-1, 1))

# 5. Visualize out-of-sample fit (expect R > 0.999)
dnn_test.regressionGraph()
dnn_test.outTrgCorrGraph('full', style='line', classNames=[
                         'y(t) [unseen test]'])

pass
