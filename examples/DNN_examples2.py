"""
Real-World Engineering & Applied Science Examples Suite
=============================================================================

Practical, industry-inspired dynamic and static neural network applications
built with the custom `DNN` framework—demonstrating time-series forecasting,
predictive maintenance, battery state-of-charge estimation, active suspension
control, financial volatility modeling, and ECG denoising.

Curriculum & Example Index:
    - ex_01_smart_grid_load_forecasting()   [Energy]     Multi-input (temperature + hour +
                                                         previous load) NARX-style hourly
                                                         power grid demand forecasting.
    - ex_02_lithium_battery_soc_estimator() [EV / BMS]   Recurrent Elman state observer
                                                         estimating Lithium-Ion Battery
                                                         State-of-Charge (SoC) from voltage,
                                                         current, and cell temperature.
    - ex_03_cnc_spindle_predictive_maint()  [Industry]   Multi-class vibration fault classifier
                                                         (Healthy, Unbalance, Bearing Wear,
                                                         Misalignment) with confusion matrix.
    - ex_04_ecg_powerline_noise_filter()    [Biomedical] Adaptive Tapped-Delay-Line (TDL)
                                                         filter removing 50/60 Hz AC hum
                                                         from a biomedical ECG heartbeat signal.
    - ex_05_hvac_thermal_zone_control()     [Buildings]  MIMO coupled building thermal model
                                                         predicting room temperature & humidity
                                                         from heater power, airflow, and weather.
    - ex_06_robotic_arm_inverse_kinematics()[Robotics]   2-DOF planar robotic manipulator
                                                         learning nonlinear inverse kinematics
                                                         with Bayesian Regularization (TA.NO.BR).
    - ex_07_vehicle_active_suspension()     [Automotive] Dynamic quarter-car suspension
                                                         system identification over road bumps
                                                         using a Focused TDNN (FTDNN).
    - ex_08_financial_volatility_garch()    [Quant Fin]  Recurrent nonlinear volatility
                                                         estimator tracking volatility clustering
                                                         on daily asset return shocks.

Usage:
    Run any individual example function directly or execute the module:
        $ python DNN_true_life_ex.py
"""

import numpy as np
from DNN import DNN, TF, TA
import sys


def ex_01_smart_grid_load_forecasting():
    """
    Energy & Smart Grids: Hourly Electrical Load Forecasting.

    Utilities must forecast short-term power demand (normalized MW) based on ambient
    temperature (heating/cooling nonlinear U-curve), time-of-day diurnal cycles,
    and thermal inertia from recent demand history.

    Architecture:
      - Multi-input (`weather`: [temp, sin_hour, cos_hour], `prev-load`: y(k-1))
      - Hidden layer (`grid-hidden`, neuronN=6, tansig) with TDL delay=[0, 1]
      - Output layer (`mw-forecast`, neuronN=1, purelin) trained via Levenberg-Marquardt

    What we are looking for:
      - Smooth generalization from Week 1 (training) to unseen Week 2 without phase lag.
      - Accurate capture of both quadratic HVAC temperature sensitivity and sharp
        evening demand peaks (~19:00) on the correlation plot (`outTrgCorrGraph`).

    Good results ranges:
      - Train MSE: `< 1e-4` (typically `1e-5 .. 5e-5`)
      - Unseen Week 2 Test MSE: `< 5e-4` (RMSE `< 0.022` normalized load, ~2% peak error)
      - Visual check: Predicted curve tightly overlaps target curve across all 168 hours.
    """
    print("\n=== Real-Life 01: Smart Grid Hourly Load Forecasting ===")

    seed = 42
    np.random.seed(seed)

    def generate_week(start_hour: int, num_hours: int):
        hours = np.arange(start_hour, start_hour +
                          num_hours, dtype=DNN.M_DTYPE)
        hour_of_day = hours % 24.0

        temp_c = (18.0 + 7.0 * np.sin(2.0 * np.pi * (hour_of_day - 8.0) / 24.0)
                  + 4.0 * np.cos(2.0 * np.pi * hours / 96.0))
        sin_h = np.sin(2.0 * np.pi * hour_of_day / 24.0)
        cos_h = np.cos(2.0 * np.pi * hour_of_day / 24.0)

        temp_norm = (temp_c - 18.0) / 12.0
        weather = np.column_stack([temp_norm, sin_h, cos_h])

        load = np.zeros(num_hours, dtype=DNN.M_DTYPE)
        for k in range(num_hours):
            l_prev = load[k - 1] if k >= 1 else 0.2
            hvac_demand = 0.45 * (temp_norm[k] ** 2)
            evening_peak = 0.35 * \
                np.exp(-0.5 * ((hour_of_day[k] - 19.0) / 2.5) ** 2)
            base_cycle = 0.25 * sin_h[k]
            load[k] = 0.40 * l_prev + 0.60 * \
                (hvac_demand + evening_peak + base_cycle)

        prev_load = np.roll(load, 1)
        prev_load[0] = 0.2
        return weather, prev_load.reshape(-1, 1), load.reshape(-1, 1)

    # 1. Generate contiguous Week 1 (train) and Week 2 (out-of-sample test)
    weather_tr, prev_tr, load_tr = generate_week(0, 168)
    weather_te, prev_te, load_te = generate_week(168, 168)

    # 2. Build Multi-Input Load Forecaster (contiguous time sequence)
    dnn = DNN(
        inputs=[
            DNN.IN('weather', weather_tr),
            DNN.IN('prev-load', prev_tr)
        ],
        layers=[
            DNN.LAY(
                id='grid-hidden',
                cnn=[
                    DNN.LW('weather', delay=[0, 1]),
                    DNN.LW('prev-load', delay=0)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='mw-forecast',
                cnn=[DNN.LW('grid-hidden', delay=0)],
                neuronN=1,
                target=DNN.TRG(load_tr),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    dnn.print('short')
    dnn.view()

    # 3. Train using Levenberg-Marquardt
    print("\n--- Training Smart Grid Load Forecaster (TA.NO.LM) ---")
    dnn.train(TA.NO.LM(epoch=150, goal=1e-5), prnt=True, showTrainGraph=False)

    # 4. Evaluate generalization on contiguous unseen Week 2
    preds_te = dnn.sim(
        [[weather_te, 'weather'], [prev_te, 'prev-load']],
        [[load_te, 'mw-forecast']],
        prnt='short',
        ret='full'
    )[0].reshape(-1, 1)
    test_mse = float(np.mean((preds_te - load_te) ** 2))
    test_mae = float(np.mean(np.abs(preds_te - load_te)))
    print("\n[Evaluation — Unseen Week 2 (168h)]")
    print(f"  Forecast MSE : {test_mse:.6f}  (target: < 0.000500)")
    print(f"  Forecast MAE : {test_mae:.6f}  (normalized load units)")

    dnn.outTrgCorrGraph()


def ex_02_lithium_battery_soc_estimator():
    """
    Electric Vehicles / BMS: Lithium-Ion Battery State-of-Charge (SoC) Observer.

    In Battery Management Systems (BMS), State-of-Charge (0.0 to 1.0) cannot be
    measured directly by a sensor; it must be inferred dynamically from terminal
    voltage V(k), discharge/charge current I(k), and cell temperature T(k) under
    nonlinear internal resistance and polarization relaxation.

    Architecture:
      - Recurrent Elman-style state observer (`bms-state`, delay=1) integrating
        current pulses and voltage relaxation curves across a drive cycle.

    What we are looking for:
      - Ability of the recurrent hidden state (`delay=1`) to act as a coulomb-counting
        integrator while correcting drift using noisy terminal voltage & temperature.
      - Smooth downward SoC tracking without jitter from high-frequency current pulses.

    Good results ranges:
      - Train MSE: `< 5e-5` (typically `1e-5 .. 3e-5`)
      - Mean Absolute SoC Estimation Error (MAE): `< 1.0%` (excellent: `< 0.5%`;
        industrial BMS benchmark is `< 2.0%`)
      - Max instantaneous error: `< 2.5%` across the drive cycle.
    """
    print("\n=== Real-Life 02: EV Lithium-Ion Battery SoC Estimator ===")

    seed = 43
    np.random.seed(seed)

    # 1. Simulate 180-step dynamic EV drive cycle (acceleration bursts + regenerative braking)
    Q = 180
    t = np.arange(Q, dtype=DNN.M_DTYPE)

    # Current I(k): positive = discharge, negative = regen charging (normalized [-1, 1])
    current = 0.45 * np.sin(2.0 * np.pi * t / 25.0) + \
        0.35 * np.sign(np.sin(2.0 * np.pi * t / 40.0))
    current = np.clip(current + 0.15, -0.8, 1.0)

    # Cell temperature rises gradually under sustained discharge
    temp = 0.2 + 0.3 * (t / Q) + 0.05 * np.sin(2.0 * np.pi * t / 50.0)

    # True internal battery states: SoC(k) and RC polarization voltage v_rc(k)
    soc = np.zeros(Q, dtype=DNN.M_DTYPE)
    v_rc = np.zeros(Q, dtype=DNN.M_DTYPE)
    voltage = np.zeros(Q, dtype=DNN.M_DTYPE)

    soc[0] = 0.85  # Start at 85% charge
    for k in range(Q):
        if k > 0:
            soc[k] = np.clip(soc[k - 1] - 0.0045 * current[k - 1], 0.05, 1.0)
            v_rc[k] = 0.75 * v_rc[k - 1] + 0.08 * current[k - 1]
        # Nonlinear Open-Circuit Voltage OCV(SoC) - I*R0 - V_rc + sensor noise
        ocv = 0.6 + 0.45 * np.tanh(3.0 * (soc[k] - 0.35))
        r_int = 0.12 * (1.2 - 0.3 * temp[k])
        voltage[k] = ocv - r_int * current[k] - \
            v_rc[k] + 0.008 * np.random.randn()

    sensors = np.column_stack([voltage, current, temp])

    # 2. Build Recurrent BMS State Observer
    bms_net = DNN(
        inputs=[DNN.IN('cell-sensors', sensors)],
        layers=[
            DNN.LAY(
                id='bms-state',
                cnn=[
                    DNN.LW('cell-sensors', delay=[0, 1]),
                    DNN.LW('bms-state', delay=1)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='soc-out',
                cnn=[DNN.LW('bms-state', delay=0)],
                neuronN=1,
                target=DNN.TRG(soc.reshape(-1, 1)),
                tf=TF.logsig
            )
        ],
        seed=seed
    )

    bms_net.print('short')
    bms_net.view()

    # 3. Train BMS Observer via Levenberg-Marquardt (RTRL Jacobian)
    print("\n--- Training Recurrent Battery SoC Observer (TA.NO.LM) ---")
    bms_net.train(TA.NO.LM(epoch=150, goal=1e-5),
                  prnt=True, showTrainGraph=False)

    soc_est = bms_net.sim(prnt='', ret='full')[0].flatten()
    mae_pct = float(np.mean(np.abs(soc_est - soc)) * 100.0)
    max_err_pct = float(np.max(np.abs(soc_est - soc)) * 100.0)
    print("\n[Evaluation — Drive Cycle SoC Tracking]")
    print(f"  Mean Absolute Error (MAE) : {mae_pct:.2f}%  (target: < 1.00%)")
    print(
        f"  Max Peak Error            : {max_err_pct:.2f}%  (target: < 2.50%)")

    bms_net.outTrgCorrGraph()


def ex_03_cnc_spindle_predictive_maint():
    """
    Industrial Predictive Maintenance: CNC Machine Spindle Fault Diagnostics.

    Classifies rotating machinery health from 6 accelerometer spectral/statistical
    features ([RMS, Kurtosis, Crest Factor, 1X RPM, 2X RPM, High-Freq Bearing Band])
    into 4 operational states:
      - Class 0: Healthy Baseline
      - Class 1: Rotor Unbalance (elevated 1X RPM)
      - Class 2: Shaft Misalignment (elevated 2X RPM & axial harmonics)
      - Class 3: Outer-Race Bearing Wear (high kurtosis & high-freq energy)

    What we are looking for:
      - Clean separation of overlapping noisy vibration clusters without overfitting
        (early stopping triggered via `max_fail=8` on the 15% validation split).
      - Strong diagonal dominance in `confusionGraph` and high confidence (>85%)
        on `patternGraph` test samples.

    Good results ranges:
      - Train / Validation MSE: `< 0.015` (4-class one-hot encoding)
      - Test Classification Accuracy: `94% .. 100%` (note: synthetic Gaussian noise
        `sigma=0.14` creates ~1–3% irreducible Bayes overlap between adjacent classes)
      - Confusion Matrix: Off-diagonal errors `<= 1–2` samples per class on test set.
    """
    print("\n=== Real-Life 03: CNC Spindle Predictive Maintenance Classifier ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate realistic vibration feature clusters (Q=240 samples, 60 per class)
    class_names = ['Healthy', 'Unbalance', 'Misalign', 'Bearing']
    centers = [
        np.array([0.15, 0.20, 0.20, 0.10, 0.10, 0.10],
                 dtype=DNN.M_DTYPE),  # Healthy
        np.array([0.55, 0.25, 0.30, 0.90, 0.20, 0.15],
                 dtype=DNN.M_DTYPE),  # Unbalance
        np.array([0.60, 0.30, 0.35, 0.35, 0.90, 0.20],
                 dtype=DNN.M_DTYPE),  # Misalignment
        np.array([0.70, 0.90, 0.85, 0.20, 0.25, 0.95],
                 dtype=DNN.M_DTYPE),  # Bearing Wear
    ]

    P_list, T_list = [], []
    for cls_idx, center in enumerate(centers):
        one_hot = np.zeros(4, dtype=DNN.M_DTYPE)
        one_hot[cls_idx] = 1.0
        for _ in range(60):
            sample = np.clip(
                center + 0.14 * np.random.randn(6).astype(DNN.M_DTYPE), 0.0, 1.2)
            P_list.append(sample)
            T_list.append(one_hot)

    perm = np.random.permutation(len(P_list))
    P = np.array(P_list, dtype=DNN.M_DTYPE)[perm]
    T = np.array(T_list, dtype=DNN.M_DTYPE)[perm]

    # 2. Build 6-10-4 Fault Diagnostic Classifier with 70/15/15 split
    dnn = DNN(
        inputs=[DNN.IN('accel-feats', P)],
        layers=[
            DNN.LAY(
                id='diag-hidden',
                cnn=[DNN.LW('accel-feats')],
                neuronN=10,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='fault-out',
                cnn=[DNN.LW('diag-hidden')],
                neuronN=4,
                target=DNN.TRG(T),
                tf=TF.logsig
            )
        ],
        dataDivRat=[0.70, 0.15, 0.15],
        seed=seed
    )

    dnn.print('short')
    dnn.view()

    # 3. Train with Resilient Backpropagation (TA.SGD.RBP) & validation early stopping
    print("\n--- Training Vibration Fault Classifier (TA.SGD.RBP) ---")
    dnn.train(TA.SGD.RBP(epoch=350, goal=1e-3, max_fail=8),
              prnt=True, showTrainGraph=False)

    test_preds = dnn.sim('test', prnt='short', ret='full')[0]
    test_trgs = dnn._layers[1]._extSimTrg
    pred_cls = np.argmax(test_preds, axis=1).flatten()
    true_cls = np.argmax(test_trgs, axis=1).flatten()
    acc = float(np.mean(pred_cls == true_cls) * 100.0)
    n_test = len(true_cls)
    n_correct = int(np.sum(pred_cls == true_cls))
    print(f"\n[Evaluation — Test Split ({n_test} samples)]")
    print(
        f"  Fault Classification Accuracy : {acc:.2f}% \n({n_correct}/{n_test} correct, target: > 94.0%)")

    dnn.confusionGraph(classNames=class_names)
    dnn.patternGraph(inp='test', classNames=class_names, maxSamples=16)


def ex_04_ecg_powerline_noise_filter():
    """
    Biomedical Signal Processing: Adaptive ECG 50 Hz Powerline Interference Canceller.

    Electrocardiogram (ECG) recordings are frequently corrupted by 50 Hz mains
    hum induced through electrode cables. Using an auxiliary reference sensor
    picking up the mains phase `v(k)` and a 4-tap Tapped Delay Line ADALINE
    (`delay=[0, 1, 2, 3]`), the network estimates and subtracts the exact
    corrupted harmonic interference—recovering clean P-QRS-T cardiac waveforms.

    What we are looking for:
      - In classic Widrow-Hoff adaptive noise cancellation, the network target is
        `measured_ecg = clean_ecg + hum`. Because `clean_ecg` is uncorrelated with
        the 50 Hz reference, minimizing MSE forces `network_out -> coupled_hum`,
        making the residual error `e = target - out` equal to `clean_ecg`!
      - Note that `trainPrf` converges toward the clean ECG signal power (~0.032),
        NOT zero—this is expected and mathematically optimal.

    Good results ranges:
      - Final Train MSE (`trainPrf`): `~0.031 .. 0.035` (equals variance of clean ECG)
      - SNR Before Filtering: `~3.0 dB` (heavily corrupted)
      - SNR After Filtering (steady-state `k >= 4`): `> 25 dB` (typically `35 .. 60 dB`,
        representing a `+25 to +55 dB` noise suppression gain).
    """
    print("\n=== Real-Life 04: Biomedical ECG 50 Hz Adaptive Noise Cancellation ===")

    seed = 42
    np.random.seed(seed)

    # 1. Synthesize clean P-QRS-T heartbeat waveform (fs = 250 Hz, Q = 250
    #    samples = 1 sec)
    Q = 250
    fs = 250.0
    t = np.arange(Q, dtype=DNN.M_DTYPE) / fs

    def gaussian_wave(t_arr, mu, sigma, amp):
        return amp * np.exp(-0.5 * ((t_arr - mu) / sigma) ** 2)

    # P wave, Q dip, sharp R peak, S dip, T wave
    clean_ecg = (
        gaussian_wave(t, 0.20, 0.025, 0.15)
        - gaussian_wave(t, 0.33, 0.010, 0.12)
        + gaussian_wave(t, 0.36, 0.012, 1.00)
        - gaussian_wave(t, 0.39, 0.012, 0.25)
        + gaussian_wave(t, 0.58, 0.045, 0.30)
    ).astype(DNN.M_DTYPE)

    # 50 Hz powerline reference + nonlinearly phase-shifted/attenuated coupling
    # into ECG leads
    ref_50hz = np.sin(2.0 * np.pi * 50.0 * t)
    coupled_hum = 0.28 * np.sin(2.0 * np.pi * 50.0 * t + 0.65) \
        + 0.08 * np.cos(2.0 * np.pi * 50.0 * t - 0.30)

    measured_ecg = clean_ecg + coupled_hum

    # 2. Build 4-tap Adaptive Linear Filter (ADALINE)
    ecg_filter = DNN(
        inputs=[DNN.IN('mains-ref', ref_50hz.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='adaptive-fir',
                cnn=[DNN.LW('mains-ref', delay=[0, 1, 2, 3], W=0.0)],
                b='no',
                neuronN=1,
                target=DNN.TRG(measured_ecg.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    ecg_filter.print('short')
    ecg_filter.view()

    # 3. Train via Steepest Descent (Widrow-Hoff LMS batch equivalent)
    print("\n--- Adapting FIR Weights via Steepest Descent (TA.SGD.BGD) ---")
    ecg_filter.train(TA.SGD.BGD(epoch=400, lr=0.15, goal=0.025),
                     prnt=True, showTrainGraph=False)

    est_hum = ecg_filter.sim(prnt='', ret='full')[0].flatten()
    recovered_ecg = measured_ecg - est_hum

    snr_before = float(10.0 * np.log10(
        np.sum(clean_ecg[4:] ** 2) / np.sum((measured_ecg[4:] - clean_ecg[4:]) ** 2)))
    snr_after = float(10.0 * np.log10(
        np.sum(clean_ecg[4:] ** 2) / np.sum((recovered_ecg[4:] - clean_ecg[4:]) ** 2)))
    snr_gain = snr_after - snr_before

    print("\n[Evaluation — 50 Hz Interference Suppression (steady-state k >= 4)]")
    print(f"  ECG SNR Before Filtering : {snr_before:6.2f} dB")
    print(
        f"  ECG SNR After Filtering  : {snr_after:6.2f} dB  (target: > 25.00 dB)")
    print(f"  Net Noise Suppression    : +{snr_gain:5.2f} dB")

    ecg_filter.outTrgCorrGraph()


def ex_05_hvac_thermal_zone_control():
    """
    Smart Buildings: MIMO Coupled Thermal & Humidity Zone Modeling.

    Commercial building HVAC systems exhibit strong cross-coupling: heating
    raises room temperature while lowering relative humidity, whereas humidifier
    steam and fresh-air dampers affect both states simultaneously.

    Architecture:
      - Two inputs: `actuators` ([heater_power, humidifier_valve]) and `outdoor` ([T_out, RH_out])
      - Recurrent state layer (`zone-dynamics`, delay=1)
      - Dual output heads: `temp-zone` (neuronN=1) and `humid-zone` (neuronN=1) with
        a cascaded zero-delay coupling link (`temp-zone -> humid-zone`).

    What we are looking for:
      - Simultaneous convergence of both coupled thermal and psychrometric heads
        (in `outTrgCorrGraph`, 2 stacked rows appear: one per output layer).
      - Capture of inverse thermal-humidity coupling without steady-state offset.

    Good results ranges:
      - Combined Train MSE: `< 2e-5`
      - Zone Temperature MSE: `< 2e-5` (RMSE `< 0.0045` normalized units)
      - Zone Humidity MSE: `< 2e-5` (RMSE `< 0.0045` normalized units).
    """
    print("\n=== Real-Life 05: Smart Building MIMO HVAC Thermal Zone Model ===")

    seed = 43
    np.random.seed(seed)

    Q = 150
    t = np.arange(Q, dtype=DNN.M_DTYPE)

    # Control actuator signals & outdoor weather disturbances (normalized)
    u_heat = 0.6 * np.sin(2.0 * np.pi * t / 30.0) + 0.3
    u_humid = 0.5 * np.cos(2.0 * np.pi * t / 22.0) + 0.2
    t_out = 0.4 * np.sin(2.0 * np.pi * t / 60.0) - 0.2
    rh_out = 0.3 * np.cos(2.0 * np.pi * t / 45.0) + 0.1

    actuators = np.column_stack([u_heat, u_humid])
    outdoor = np.column_stack([t_out, rh_out])

    # Coupled thermal-psychrometric room dynamics
    room_temp = np.zeros(Q, dtype=DNN.M_DTYPE)
    room_rh = np.zeros(Q, dtype=DNN.M_DTYPE)

    for k in range(Q):
        tp = room_temp[k - 1] if k >= 1 else 0.0
        hp = room_rh[k - 1] if k >= 1 else 0.0
        room_temp[k] = 0.70 * tp + 0.22 * \
            np.tanh(1.5 * u_heat[k]) + 0.08 * t_out[k]
        room_rh[k] = 0.65 * hp + 0.25 * u_humid[k] - \
            0.12 * room_temp[k] + 0.07 * rh_out[k]

    # 2. Build MIMO Building Zone Network
    hvac_net = DNN(
        inputs=[
            DNN.IN('actuators', actuators),
            DNN.IN('outdoor', outdoor)
        ],
        layers=[
            DNN.LAY(
                id='zone-dynamics',
                cnn=[
                    DNN.LW('actuators', delay=[0, 1]),
                    DNN.LW('outdoor', delay=0),
                    DNN.LW('zone-dynamics', delay=1)
                ],
                neuronN=6,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='temp-zone',
                cnn=[DNN.LW('zone-dynamics', delay=0)],
                neuronN=1,
                target=DNN.TRG(room_temp.reshape(-1, 1)),
                tf=TF.purelin
            ),
            DNN.LAY(
                id='humid-zone',
                cnn=[
                    DNN.LW('zone-dynamics', delay=0),
                    DNN.LW('temp-zone', delay=0)
                ],
                neuronN=1,
                target=DNN.TRG(room_rh.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    hvac_net.print('short')
    hvac_net.view()

    # 3. Train both HVAC output heads jointly via Levenberg-Marquardt
    print("\n--- Training MIMO Building Zone Model (TA.NO.LM) ---")
    hvac_net.train(TA.NO.LM(epoch=150, goal=1e-5),
                   prnt=True, showTrainGraph=False)

    t_pred, rh_pred = hvac_net.sim(prnt='short', ret='full')
    t_mse = float(np.mean((t_pred.flatten() - room_temp) ** 2))
    rh_mse = float(np.mean((rh_pred.flatten() - room_rh) ** 2))
    print("\n[Evaluation — Coupled Zone Dynamics]")
    print(f"  Zone Temperature MSE : {t_mse:.6f}  (target: < 0.000020)")
    print(f"  Zone Humidity MSE    : {rh_mse:.6f}  (target: < 0.000020)")

    hvac_net.outTrgCorrGraph()


def ex_06_robotic_arm_inverse_kinematics():
    """
    Robotics: 2-DOF Planar Manipulator Nonlinear Inverse Kinematics.

    Forward kinematics maps joint angles (theta1, theta2) to end-effector
    Cartesian coordinates (x, y) for link lengths L1=1.0 m, L2=0.8 m:
        x = L1 * cos(theta1) + L2 * cos(theta1 + theta2)
        y = L1 * sin(theta1) + L2 * sin(theta1 + theta2)

    Learning the inverse mapping `(x, y) -> (theta1, theta2)` from noisy encoder
    measurements demonstrates nonlinear multi-output function approximation
    across a 2D robotic workspace using Scaled Conjugate Gradient (`TA.CGM.SCG`).

    What we are looking for:
      - Smooth trigonometric inversion across both joint angles (`theta1`, `theta2`)
        without overfitting the 2 mm optical tracking noise.
      - Tight alignment along the `a = t` diagonal with Pearson `R > 0.998` on both
        train and test splits in `regressionGraph`.

    Good results ranges:
      - Joint Angle MSE (Train & Test): `< 2e-4 rad^2` (angular RMSE `< 0.8 deg`)
      - Regression Correlation `R`: `>= 0.998` (ideal `1.000`)
      - End-Effector Cartesian Positioning Error (Test Set): `< 5.0 mm`
        (near the `~2.8 mm` 2D measurement noise floor).
    """
    print("\n=== Real-Life 06: 2-DOF Robotic Arm Inverse Kinematics ===")

    seed = 42
    np.random.seed(seed)

    # 1. Sample 140 reachable elbow-up configurations in a smooth, one-to-one quadrant
    Q = 140
    L1, L2 = 1.0, 0.8
    reach = L1 + L2
    theta1 = np.random.uniform(0.1, 1.1, Q).astype(DNN.M_DTYPE)
    theta2 = np.random.uniform(0.3, 1.4, Q).astype(DNN.M_DTYPE)

    # Forward kinematics + slight optical tracking noise
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2) + \
        0.002 * np.random.randn(Q)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2) + \
        0.002 * np.random.randn(Q)

    XY_raw = np.column_stack([x, y]).astype(DNN.M_DTYPE)
    XY_norm = XY_raw / reach  # normalize into [-1, 1] for tansig stability
    Angles = np.column_stack([theta1, theta2]).astype(DNN.M_DTYPE)

    # 2. Build 2-12-2 Inverse Kinematics Network
    ik_net = DNN(
        inputs=[DNN.IN('cartesian-xy', XY_norm)],
        layers=[
            DNN.LAY(
                id='ik-hidden',
                cnn=[DNN.LW('cartesian-xy')],
                neuronN=12,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='joint-angles',
                cnn=[DNN.LW('ik-hidden')],
                neuronN=2,
                target=DNN.TRG(Angles),
                tf=TF.purelin
            )
        ],
        dataDivRat=[0.80, 0.20],
        seed=seed
    )

    ik_net.print('short')
    ik_net.view()

    # 3. Train using BFGS Quasi-Newton (TA.NO.QN) for fast superlinear convergence
    print("\n--- Training Inverse Kinematics Solver with BFGS Quasi-Newton (TA.NO.QN) ---")
    ik_net.train(TA.NO.QN(epoch=300, goal=1e-5),
                 prnt=True, showTrainGraph=False)

    # 4. Verify Cartesian positioning accuracy on test targets
    pred_angles = ik_net.sim('test', prnt='short', ret='full')[
        0].reshape(-1, 2)
    true_angles = Angles[ik_net._testRng]
    true_xy = XY_raw[ik_net._testRng]
    rec_x = L1 * np.cos(pred_angles[:, 0]) + L2 * \
        np.cos(pred_angles[:, 0] + pred_angles[:, 1])
    rec_y = L1 * np.sin(pred_angles[:, 0]) + L2 * \
        np.sin(pred_angles[:, 0] + pred_angles[:, 1])

    ang_rmse_deg = float(
        np.sqrt(np.mean((pred_angles - true_angles) ** 2)) * (180.0 / np.pi))
    pos_err_mm = float(np.mean(
        np.sqrt((rec_x - true_xy[:, 0]) ** 2 + (rec_y - true_xy[:, 1]) ** 2)) * 1000.0)
    print(f"\n[Evaluation — Test Set Workspace Accuracy (L1={L1}m, L2={L2}m)]")
    print(
        f"  Joint Angle RMSE          : {ang_rmse_deg:.3f} deg  (target: < 0.800 deg)")
    print(
        f"  Mean Cartesian Pos. Error : {pos_err_mm:.2f} mm   (target: < 5.00 mm)")

    ik_net.regressionGraph()


def ex_07_vehicle_active_suspension():
    """
    Automotive Engineering: Nonlinear Quarter-Car Active Suspension Modeling.

    Models vertical sprung-mass chassis displacement `z_s(k)` excited by road
    surface bump profiles `z_r(k)` passing through nonlinear progressive cubic
    spring stiffness and asymmetric rebound/compression damping.

    Architecture:
      - Focused Time-Delay Neural Network (FTDNN) with 4-tap road history
        `delay=[0, 1, 2, 3]` capturing wheel-to-chassis travel dynamics.

    What we are looking for:
      - Accurate reproduction of both sharp positive speed-bump peaks (`t=45`)
        and negative pothole dips (`t=115`), including asymmetric rebound decay.
      - Zero overshoot or ringing on the correlation plot (`outTrgCorrGraph`).

    Good results ranges:
      - Train MSE: `< 5e-6` (typically `5e-7 .. 2e-6`)
      - Chassis Displacement RMSE: `< 2.0 mm` across `+/- 350 mm` road bumps.
    """
    print("\n=== Real-Life 07: Quarter-Car Nonlinear Suspension Dynamics ===")

    seed = 42
    np.random.seed(seed)

    # 1. Generate road surface profile (speed bumps + cobblestone roughness,
    # Q=180 steps)
    Q = 180
    t = np.arange(Q, dtype=DNN.M_DTYPE)
    road = 0.08 * np.sin(2.0 * np.pi * t / 18.0) + 0.04 * \
        np.cos(2.0 * np.pi * t / 7.0)
    # Add two sharp speed bumps
    road += 0.35 * np.exp(-0.5 * ((t - 45.0) / 3.0) ** 2)
    road -= 0.25 * np.exp(-0.5 * ((t - 115.0) / 4.0) ** 2)

    # Simulate nonlinear spring-damper chassis response
    chassis = np.zeros(Q, dtype=DNN.M_DTYPE)
    for k in range(Q):
        r0 = road[k]
        r1 = road[k - 1] if k >= 1 else 0.0
        r2 = road[k - 2] if k >= 2 else 0.0
        r3 = road[k - 3] if k >= 3 else 0.0
        vel = r0 - r1
        # Asymmetric damping (stiffer in rebound than compression) + cubic spring
        damp = 0.45 * vel if vel >= 0 else 0.25 * vel
        chassis[k] = 0.55 * r1 + 0.25 * r2 - 0.15 * r3 + damp + 0.8 * (r0 ** 3)

    # 2. Build FTDNN with 4-tap road preview/history
    susp_net = DNN(
        inputs=[DNN.IN('road-profile', road.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='damper-tdl',
                cnn=[DNN.LW('road-profile', delay=[0, 1, 2, 3])],
                neuronN=7,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='chassis-out',
                cnn=[DNN.LW('damper-tdl', delay=0)],
                neuronN=1,
                target=DNN.TRG(chassis.reshape(-1, 1)),
                tf=TF.purelin
            )
        ],
        seed=seed
    )

    susp_net.print('short')
    susp_net.view()

    # 3. Train via Levenberg-Marquardt
    print("\n--- Training Quarter-Car Suspension FTDNN (TA.NO.LM) ---")
    susp_net.train(TA.NO.LM(epoch=120, goal=1e-6),
                   prnt=True, showTrainGraph=False)

    preds = susp_net.sim(prnt='', ret='full')[0].flatten()
    mse = float(np.mean((preds - chassis) ** 2))
    rmse_mm = float(np.sqrt(mse) * 1000.0)
    print("\n[Evaluation — Chassis Displacement Tracking]")
    print(f"  Tracking MSE  : {mse:.6f}  (target: < 0.000005)")
    print(f"  Tracking RMSE : {rmse_mm:.3f} mm  (target: < 2.000 mm)")

    susp_net.outTrgCorrGraph()


def ex_08_financial_volatility_garch():
    """
    Quantitative Finance: Nonlinear Recurrent Volatility Estimator (Neural GARCH).

    Financial asset returns exhibit 'volatility clustering'—large price shocks
    are followed by persistent periods of elevated variance, with asymmetric
    leverage effects (negative return shocks spike volatility more than positive ones).

    Architecture:
      - Input: Lagged daily log-return shocks r(k-1), r(k-2) via `delay=[1, 2]`
        (strictly causal—no look-ahead bias!)
      - Recurrent state layer (`vol-state`, delay=1) maintaining latent variance memory
      - Output: Estimated conditional volatility sigma(k) trained via Levenberg-Marquardt

    What we are looking for:
      - Causal volatility regime tracking: sharp upward jumps immediately following
        large negative return shocks (`r(k-1) < 0`) and smooth exponential decay
        during calm trading days.
      - Positive volatility predictions across all regimes without collapsing to
        the unconditional mean.

    Good results ranges:
      - Conditional Volatility MSE: `< 2e-5` (typically `2e-6 .. 1.5e-5`)
      - Volatility RMSE: `< 0.0040` (`< 40 bps` daily volatility error)
      - Pearson Correlation `R` between estimated and true `sigma(k)`: `> 0.97`.
    """
    print("\n=== Real-Life 08: Financial Volatility Clustering (Neural GARCH) ===")

    seed = 42
    np.random.seed(seed)

    # 1. Simulate 160 trading days with asymmetric GARCH-like volatility clustering
    Q = 160
    returns = np.zeros(Q, dtype=DNN.M_DTYPE)
    sigma = np.zeros(Q, dtype=DNN.M_DTYPE)
    sigma[0] = 0.15

    for k in range(Q):
        if k > 0:
            shock = returns[k - 1]
            # Asymmetric leverage term: negative shocks amplify future volatility more
            asym = 1.4 if shock < 0 else 0.7
            var_k = 0.005 + 0.78 * \
                (sigma[k - 1] ** 2) + 0.18 * asym * (shock ** 2)
            sigma[k] = np.sqrt(var_k)
        returns[k] = sigma[k] * np.random.randn()

    # 2. Build Causal Recurrent Volatility Network (uses past shocks delay=[1, 2])
    vol_net = DNN(
        inputs=[DNN.IN('return-shock', returns.reshape(-1, 1))],
        layers=[
            DNN.LAY(
                id='vol-state',
                cnn=[
                    DNN.LW('return-shock', delay=[1, 2]),
                    DNN.LW('vol-state', delay=1)
                ],
                neuronN=5,
                tf=TF.tansig
            ),
            DNN.LAY(
                id='sigma-est',
                cnn=[DNN.LW('vol-state', delay=0)],
                neuronN=1,
                target=DNN.TRG(sigma.reshape(-1, 1)),
                tf=TF.purelin
            )
        ]
    )

    vol_net.print('short')
    vol_net.view()

    # 3. Train via Levenberg-Marquardt (TA.NO.LM) for fast second-order convergence
    print("\n--- Training Recurrent Volatility Estimator (TA.NO.LM) ---")
    vol_net.train(TA.NO.LM(epoch=80, goal=1e-5),
                  prnt=True, showTrainGraph=False)

    est_sigma = vol_net.sim(prnt='', ret='full')[0].flatten()
    mse = float(np.mean((est_sigma - sigma) ** 2))
    rmse = float(np.sqrt(mse))
    corr_r = float(np.corrcoef(est_sigma, sigma)[0, 1])
    print("\n[Evaluation — Conditional Volatility Tracking]")
    print(f"  Volatility MSE  : {mse:.6f}  (target: < 0.000020)")
    print(f"  Volatility RMSE : {rmse:.5f}  (target: < 0.00400)")
    print(f"  Correlation (R) : {corr_r:.4f}   (target: > 0.9700)")

    vol_net.outTrgCorrGraph()


# --- --- --- local use:

# ex_01_smart_grid_load_forecasting()
# ex_02_lithium_battery_soc_estimator()
# ex_03_cnc_spindle_predictive_maint()
# ex_04_ecg_powerline_noise_filter()
# ex_05_hvac_thermal_zone_control()
# ex_06_robotic_arm_inverse_kinematics()
# ex_07_vehicle_active_suspension()
# ex_08_financial_volatility_garch()
# exit()


# --- --- --- public:

if __name__ == "__main__":

    EXAMPLES = {
        "1": ("Energy     | Smart Grid Hourly Load Forecasting", ex_01_smart_grid_load_forecasting),
        "2": ("EV / BMS   | Lithium-Ion Battery SoC Estimator", ex_02_lithium_battery_soc_estimator),
        "3": ("Industry   | CNC Spindle Predictive Maintenance", ex_03_cnc_spindle_predictive_maint),
        "4": ("Biomedical | ECG 50 Hz Adaptive Noise Filter", ex_04_ecg_powerline_noise_filter),
        "5": ("Buildings  | MIMO HVAC Thermal Zone Model", ex_05_hvac_thermal_zone_control),
        "6": ("Robotics   | 2-DOF Arm Inverse Kinematics ", ex_06_robotic_arm_inverse_kinematics),
        "7": ("Automotive | Quarter-Car Active Suspension", ex_07_vehicle_active_suspension),
        "8": ("Quant Fin  | Financial Volatility (Neural GARCH)", ex_08_financial_volatility_garch),
    }

    arg = sys.argv[1].lower() if len(sys.argv) > 1 else None

    if arg is None:
        print("\n=== DNN Real-World Engineering Applications — Example Runner ===\n")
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
