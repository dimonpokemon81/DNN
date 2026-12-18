import scipy.io as sio
from pathlib import Path
from DNN import DNN, TA

#
#  [ BIG NETWORK BENCHMARK: Chapter 14, Fig. P14.2 (Hagan NND) ]
#

MATLAB_DIR = Path(__file__).resolve().parent.parent / "matlab"

# 1. Load exact input P (3 x 120 -> 120 x 3) and target T (1 x 120 -> 120 x 1) 
#    from MATLAB
mat = sio.loadmat(rf"{MATLAB_DIR}\p14_2_data.mat")
P = mat['P'].T.astype(DNN.M_DTYPE)
T = mat['T'].T.astype(DNN.M_DTYPE)

# 2. Import initial network weights, biases, and delays from MATLAB export
dnn = DNN.MATLAB(rf"{MATLAB_DIR}\p14_2_init.txt", inps=[P], trg=[T])

# Inspect imported architecture and dynamic sensitivity sets (X, U, SO, BPO)
dnn.print('short')
# TA.DRV.prntStates(dnn)
dnn.view()

# 3. Train with Levenberg-Marquardt matching MATLAB's trainlm defaults
stt, train_prf, _, _, grad, elapsed = dnn.train(
    TA.NO.LM(
        epoch=100,
        goal=1e-14,
    ),
    prnt=True,
    showTrainGraph=True
)

# 4. Plot output vs. target correlation and regression fit
dnn.outTrgCorrGraph()
dnn.regressionGraph()

# 5. Cross-verify RTRL, BPTT, Jacobian, and Central Finite-Difference 
#    gradients on trained weights
TA.DRV.testDrv(dnn)




