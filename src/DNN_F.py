# ##################################################################### #
#                                                                       #
#  DNN_F - 'D'ynamic 'N'eural 'N'etwork 'F'unctions                     #
#                                                                       #
#  common helper function/classes                                       #
#                                                                       #
#  @author: Pisekov Dmitriy                                             #
#           dimonpokemon81 (github)                                     #
#           pisekovdmitriy@gmail.com                                    #
#                                                                       #
# ##################################################################### #

from numpy import ndarray as ndarray
import numpy as np
import base64


class TF:  # 'T'ransfer 'F'unctions

    @staticmethod
    def purelin(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `purelin` transfer function

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'purelin'

        if not drv:
            return n

        return np.eye(n.size, dtype=n.dtype)

    @staticmethod
    def hardlim(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `hardlim` transfer function

        if n[i,j] >= 0  -> a[i,j] = 1 
         otherwise      -> a[i,j] = 0  

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'hardlim'

        if drv:
            TF.__raiseException(
                "[ TF.hardlim ] Cannot be used with 'drv = true'")

        return (n >= 0).astype(np.int8)

    @staticmethod
    def hardlims(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `hardlims` transfer function

        if n[i,j] >= 0 -> a[i,j] = +1
          otherwise    -> a[i,j] = -1

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'hardlims'

        if drv:
            TF.__raiseException(
                "[ TF.hardlims ] Cannot be used with 'drv = true'")

        return np.where(n >= 0, np.int8(1), np.int8(-1))

    @staticmethod
    def poslin(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `poslin` positive linear transfer function

        if n[i,j] >= 0  -> a[i,j] = n[i,j]
         otherwise      -> a[i,j] = 0

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'poslin'

        if not drv:
            return np.maximum(0.0, n)

        return np.diag(np.ravel((n >= 0).astype(n.dtype)))

    @staticmethod
    def satlins(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `satlins` symmetric saturating linear transfer function

        if n[i,j] < -1  -> a[i,j] = -1
        if -1 <= n <= 1 -> a[i,j] = n[i,j]
        if n[i,j] > 1   -> a[i,j] = +1

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'satlins'

        if not drv:
            return np.clip(n, -1.0, 1.0)

        return np.diag(np.ravel(((n >= -1.0) & (n <= 1.0)).astype(n.dtype)))

    @staticmethod
    def logsig(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `logsig` transfer function
                           1
        return `f(n)` = -------
                             -n
                        1 + e

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'logsig'

        exp_neg_n = np.exp(-np.clip(n, -500, 500))
        out = 1.0 / (1.0 + exp_neg_n)

        if not drv:
            return out

        return np.diag(np.ravel(out * (1.0 - out)))

    @staticmethod
    def tansig(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `tansig` hyperbolic tangent sigmoid transfer function
                           2
        return `f(n)` = ------- - 1
                             -2n
                         1 + e 

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'tansig'

        tan_val = np.tanh(n)

        if not drv:
            return tan_val

        return np.diag(np.ravel(1.0 - tan_val**2))

    @staticmethod
    def softmax(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `softmax` transfer function
                           n_i
                          e
        return `f(n)` = --------
                         sum(e^n)

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'softmax'

        axis = 1 if n.ndim == 3 else 0
        max_val = np.max(n, axis=axis, keepdims=True)
        shift_exp = np.exp(n - max_val)
        s = shift_exp / np.sum(shift_exp, axis=axis, keepdims=True)

        if not drv:
            return s

        s_col = s.reshape(-1, 1)
        return np.diagflat(s_col) - (s_col @ s_col.T)

    @staticmethod
    def square(n: ndarray | None = None, drv: bool = False) -> ndarray | str:
        """
        `square` simple square transfer function
                         2
        return `f(n)` = n

        Supports: (Q, N, 1), (N, 1) and (N,)
        """
        if n is None:
            return 'square'

        if not drv:
            return n ** 2

        return np.diag(np.ravel(2.0 * n))

    @staticmethod
    def resTF(name: str):
        """
        resolve transfer function by 'name'
        """
        tf_map = {
            'purelin': TF.purelin,
            'hardlim': TF.hardlim,
            'hardlims': TF.hardlims,
            'poslin': TF.poslin,
            'satlins': TF.satlins,
            'logsig': TF.logsig,
            'tansig': TF.tansig,
            'softmax': TF.softmax,
            'square': TF.square,
        }
        return tf_map.get(name)

    @staticmethod
    def __raiseException(msg: str):
        msg = f"{Col.FGRED}{msg}{Col.ENDC}"
        raise Exception(msg)


# 'S'earch 'F'unctions:

class SFNC:
    """ 'S'earch 'F'unctions """

    def srchbac(X, dX, gX, perfa, dperfa, delta, tol, ch_perf, ta):
        """
        `srchbac` is a linear search routine. It searches in a given direction
        to locate the minimum of the performance function in that direction.
        It uses a technique called backtracking.

        `X` -> Vector containing current values of weights and biases \n
        `dX` -> Search direction vector \n
        `gX` -> Gradient vector \n
        `perfa`  -> Performance value at current `X` \n
        `dperfa` -> Slope of performance value at current `X` in direction of `dX` \n
        `delta`  -> Initial step size \n
        `tol`    -> Tolerance on search \n
        `ch_perf`-> Change in performance on previous step \n
        `ta`     -> Training algorithm \n

        """

        a = []
        retcode1 = []
        perfb = 0
        net = ta.net
        gX_temp = None
        lambda_old = None
        perfb_old = None

        #  ALGORITHM PARAMETERS
        scale_tol = ta.scal_tol
        alpha = ta.alpha
        beta = ta.beta
        low_lim = ta.low_lim
        up_lim = ta.up_lim
        maxstep = ta.maxstep
        minstep = ta.minstep
        norm_dX = np.linalg.norm(dX)
        #  New minimum lambda may depend on dperfa
        minlambda = min(minstep/norm_dX, minstep/np.linalg.norm(dperfa))
        maxlambda = maxstep/norm_dX
        cnt1 = 0
        cnt2 = 0
        start = 1

        #  TAKE INITIAL STEP
        _lambda = np.array([[1]])

        #  We check influence of this condition on solution.
        #  FIND FIRST STEP SIZE
        delta_star = np.abs(-2*ch_perf/dperfa)
        _lambda = np.maximum(_lambda, delta_star)
        X_temp = X + _lambda*dX
        ta.setWb(X_temp)

        #  CALCULATE PERFORMANCE AT NEW POINT
        perfb, _, _ = net.clcPerf()
        g_flag = 0
        cnt1 = cnt1 + 1
        count = 0

        # MINIMIZE ALONG A LINE (BACKTRACKING)
        retcode = 4

        while True:

            retcodeStop = (retcode <= 3)
            if retcodeStop:
                break

            if np.isnan(perfb):
                perfb = perfa
                # no change
                a = 0
                retcode = 0
                retcode1 = [cnt1, cnt2, retcode]
                return a, gX, perfb, retcode1, delta, tol

            count = count+1

            # Condition Alpha changed
            perfFlag = ((perfb <= perfa + alpha*_lambda*dperfa) or
                        ((perfb < perfa) and (perfa < -alpha*_lambda*dperfa)))
            lamdaFlag2 = (_lambda < minlambda)

            if perfFlag:      # CONDITION ALPHA IS SATISFIED

                gFlag = (g_flag == 0)
                if gFlag:
                    gX_temp = -ta.get_gWb()
                dperfb = gX_temp.T@dX

                dperfFlag = (dperfb < beta * dperfa)

                if dperfFlag:  # CONDITION BETA IS NOT SATISFIED

                    startFlag = (start == 1) and (norm_dX < maxstep)

                    if startFlag:

                        #  Condition Alpha changed
                        while True:

                            perfStop = not (((perfb <= perfa+alpha*_lambda*dperfa) or
                                             ((perfb < perfa) and (perfa < -alpha*_lambda*dperfa)))
                                            and (dperfb < beta*dperfa) and (_lambda < maxlambda))
                            if perfStop:
                                break

                            #  INCREASE STEP SIZE UNTIL BETA CONDITION IS SATISFIED

                            lambda_old = _lambda
                            perfb_old = perfb
                            _lambda = np.minimum(2*_lambda, maxlambda)
                            X_temp = X + _lambda*dX
                            ta.setWb(X_temp)
                            perfb, _, _ = net.clcPerf()
                            cnt1 = cnt1 + 1
                            g_flag = 0

                            #  Condition Alpha changed

                            perfFlag2 = (perfb <= perfa+alpha*_lambda*dperfa)\
                                or ((perfb < perfa) and (perfa < -alpha*_lambda*dperfa))

                            if perfFlag2:
                                gX_temp = -ta.get_gWb()
                                dperfb = gX_temp.T@dX
                                g_flag = 1

                    lamdaFlag = (_lambda < 1) or ((_lambda > 1) and
                                                  (perfb > perfa+alpha*_lambda * dperfa))
                    lamdaFlag3 = ((_lambda > 1) and (
                        perfb <= perfa+alpha*_lambda*dperfa))

                    if lamdaFlag:
                        lambda_lo = np.minimum(_lambda, lambda_old)
                        lambda_diff = np.abs(lambda_old - _lambda)
                        if (_lambda < lambda_old):
                            perf_lo = perfb
                            perf_hi = perfb_old
                        else:
                            perf_lo = perfb_old
                            perf_hi = perfb

                        while True:

                            dperfStop = not ((dperfb < beta*dperfa)
                                             and (lambda_diff > minlambda))
                            if dperfStop:
                                break

                            lambda_incr = -dperfb*(lambda_diff ** 2) / \
                                (2*(perf_hi - (perf_lo+dperfb*lambda_diff)))
                            if (lambda_incr < 0.2*lambda_diff):
                                lambda_incr = 0.2*lambda_diff

                            # UPDATE X
                            _lambda = lambda_lo + lambda_incr
                            X_temp = X + _lambda*dX
                            ta.setWb(X_temp)
                            perfb, _, _ = net.clcPerf()
                            g_flag = 0
                            cnt2 = cnt2 + 1

                            # Condition Alpha changed
                            perfFlag3 = (perfb > perfa + alpha*_lambda*dperfa) and \
                                ((perfb >= perfa) or (perfa >= -alpha*_lambda*dperfa))

                            if perfFlag3:
                                lambda_diff = lambda_incr
                                perf_hi = perfb
                            else:
                                gX_temp = -ta.get_gWb()
                                dperfb = gX_temp.T@dX
                                g_flag = 1
                                if (dperfb < beta*dperfa):
                                    lambda_lo = _lambda
                                    lambda_diff = lambda_diff - lambda_incr
                                    perf_lo = perfb

                        retcode = 0

                        #  IF low perf is smaller than new one, we use smaller
                        dperfFlag2 = ((dperfb < beta*dperfa)
                                      or (perf_lo < perfb))

                        if dperfFlag2:    # COULDN'T SATISFY BETA CONDITION
                            perfb = perf_lo
                            _lambda = lambda_lo
                            X_temp = X + _lambda*dX
                            ta.setWb(X_temp)
                            perfb, _, _ = net.clcPerf()
                            g_flag = 0
                            cnt2 = cnt2 + 1
                            retcode = 3
                    #  For large lambda and condition alpha satisfied we must return
                    elif lamdaFlag3:
                        retcode = 0

                    if (_lambda * norm_dX > 0.99*maxstep):   # MAXIMUM STEP TAKEN
                        retcode = 2
                else:
                    retcode = 0
                    if (_lambda*norm_dX > 0.99*maxstep):     # MAXIMUM STEP TAKEN
                        retcode = 2

            elif lamdaFlag2:  # MINIMUM STEPSIZE REACHED
                retcode = 1
            else:             # CONDITION ALPHA IS NOT SATISFIED - REDUCE THE STEP SIZE

                if start == 1:
                    # FIRST BACKTRACK, QUADRATIC FIT
                    lambda_temp = -dperfa/(2*(perfb - perfa - dperfa))
                else:
                    #  LOCATE THE MINIMUM OF THE CUBIC INTERPOLATION
                    mat_temp = np.array([[1/_lambda[0][0] ** 2, -1/lambda_old[0][0] ** 2],
                                         [-lambda_old[0][0]/_lambda[0][0] ** 2,
                                          _lambda[0][0]/lambda_old[0][0] ** 2]])
                    mat_temp = mat_temp/(_lambda[0][0] - lambda_old[0][0])
                    vec_temp = np.array([[perfb - perfa - dperfa[0][0]*_lambda[0][0]],
                                         [perfb_old - perfa - lambda_old[0][0]*dperfa[0][0]]])
                    cub_coef = mat_temp@vec_temp
                    c1 = cub_coef[0]
                    c2 = cub_coef[1]
                    disc = c2 ** 2 - 3*c1*dperfa
                    if disc < 0:
                        disc = 0
                    if c1 == 0:
                        lambda_temp = -dperfa/(2*c2)
                    else:
                        lambda_temp = (-c2 + np.sqrt(disc))/(3*c1)

                #  CHECK TO SEE THAT LAMBDA DECREASES ENOUGH
                if lambda_temp > up_lim*_lambda:
                    lambda_temp = up_lim*_lambda

                #  SAVE OLD VALUES OF LAMBDA AND FUNCTION DERIVATIVE
                lambda_old = _lambda
                perfb_old = perfb

                #  CHECK TO SEE THAT LAMBDA DOES NOT DECREASE TOO MUCH
                if lambda_temp < low_lim*_lambda:
                    _lambda = low_lim*_lambda
                else:
                    _lambda = lambda_temp

                #  COMPUTE PERFORMANCE AND SLOPE AT NEW END POINT
                X_temp = X + _lambda*dX

                ta.setWb(X_temp)
                perfb, _, _ = net.clcPerf()
                g_flag = 0
                cnt2 = cnt2 + 1

                # Check for lambda NAN
                if np.isnan(_lambda):
                    perfb = perfa
                    # no change
                    a = 0
                    retcode = 0
                    retcode1 = [cnt1, cnt2, retcode]
                    return a, gX, perfb, retcode1, delta, tol

            start = 0

        # We update variables if results OK
        perfFlag4 = (perfb <= perfa)

        if perfFlag4:
            gFlag2 = (g_flag == 0)
            if gFlag2:
                gX = -ta.get_gWb()
            else:
                gX = gX_temp
            a = _lambda
        else:
            perfb = perfa
            # No change
            a = 0

        #  CHANGE INITIAL STEP SIZE TO PREVIOUS STEP
        delta = a
        if delta < ta.delta:
            delta = ta.delta
        #  We always update the tolerance.
        tol = delta/scale_tol
        retcode1 = [cnt1, cnt2, retcode]

        return a, gX, perfb, retcode1, delta, tol

    def srchcha(X, dX, gX, perf, dperf, delta, tol, ch_perf, ta):
        """
        `srchcha` is a linear search routine. It searches in a given direction 
           to locate the minimum of the performance function in that direction.
           It uses a technique based on the method of Charalambous.

        `X` -> Vector containing current values of weights and biases \n
        `dX` -> Search direction vector \n
        `gX` -> Gradient vector \n
        `perf`  -> Performance value at current `X` \n
        `dperf` -> Slope of performance value at current `X` in direction of `dX` \n 
        `delta` -> Initial step size \n
        `tol` -> Tolerance on search \n
        `ch_perf` -> Change in performance on previous step \n
        `ta` -> Training algorithm \n

        """

        # Create broadcast variables
        a = None
        retcode = None
        X_temp = None
        NaNFlag = None
        whileStop = None

        # ALGORITHM PARAMETERS
        scale_tol = ta.scal_tol
        alpha = ta.alpha
        beta = ta.beta
        gama = ta.gama
        gama1 = 1 - gama
        # We need the following parameters to avoid very
        # small increasing steps
        minstep = ta.minstep

        # STEP SIZE INCREASE FACTOR FOR INTERVAL LOCATION
        scale = 3

        # INITIALIZE
        a = 0
        perfa = perf
        dperfa = dperf
        cnt1 = 0
        cnt2 = 0

        # FIND FIRST STEP SIZE
        # delta_star must be always positive
        delta_star = np.abs(-2*ch_perf/dperf)
        delta = np.maximum(delta, delta_star)
        b = delta

        # CALCULATE PERFORMANCE, GRADIENT AND SLOPE AT POINT B
        X_temp = X + b*dX
        ta.setWb(X_temp)
        perfb, _, _ = ta.net.clcPerf()
        gX_b = -ta.get_gWb()
        dperfb = gX_b.T@dX
        cnt1 = cnt1 + 1

        # If perfb is NaN we return, also dperfb
        NaNFlag = not np.isnan(perfb) and not np.isnan(dperfb)
        if NaNFlag:
            if (perfa < perfb):
                amin = a
                minperf = perfa
                dperfmin = dperfa
                gX_1 = gX
            else:
                amin = b
                minperf = perfb
                dperfmin = dperfb
                gX_1 = gX_b
            bma = b - a

            # LOCATE THE MINIMUM POINT BY THE CHARALAMBOUS METHOD
            while True:

                whileStop = not (
                    (bma > tol)
                    and (perfb != perfa)
                    and ((minperf > perf + alpha * amin * dperf) or
                         (abs(dperfmin) > abs(beta * dperf))) and (cnt2 < 100))
                if whileStop:
                    break

                # IF THE SLOPE AT B IS NEGATIVE INCREASE OR DECREASE THE
                # STEP SIZE BY SCALE
                # We check we are above minimum step
                if (dperfb < 0) and (delta > minstep):
                    # IF FUNCTION IS HIGHER, DECREASE STEP SIZE BY SCALE
                    if (perfb > perfa):
                        delta = delta/scale
                    else:
                        delta = scale*delta
                else:
                    # IF THE SLOPE AT B IS POSITIVE DO A CUBIC INTERPOLATION
                    # FOR THE MINIMUM
                    ww = 3*(perfa - perfb)/(b-a) + dperfa + dperfb
                    w_gagb = ww**2 - dperfa*dperfb
                    if w_gagb < 0:
                        w_gagb = 0
                    v = np.sqrt(w_gagb)
                    denom_delta = (dperfb - dperfa + 2*v)
                    if denom_delta == 0:
                        delta = max(gama * bma, gama1 * bma)
                    else:
                        delta_star = (b - a) * \
                            (1 - (dperfb + v - ww) / denom_delta)
                        delta = max(gama * bma, min(delta_star, gama1 * bma))

                # CALCULATE PERFORMANCE AND SLOPE AT TEST POINT
                b_test = a + delta
                X_temp = X + b_test*dX
                ta.setWb(X_temp)
                perfbt, _, _ = ta.net.clcPerf()
                gX_temp = -ta.get_gWb()
                dperfbt = gX_temp.T@dX
                cnt2 = cnt2 + 1

                # USE TEST POINT TO UPDATE ENDPOINTS
                if (b_test > b):
                    a = b
                    perfa = perfb
                    dperfa = dperfb
                    gX = gX_b
                    b = b_test
                    perfb = perfbt
                    dperfb = dperfbt
                    gX_b = gX_temp
                else:
                    if (dperfbt > 0) or (perfbt > perfa):
                        b = b_test
                        perfb = perfbt
                        dperfb = dperfbt
                        gX_b = gX_temp
                    else:
                        a = b_test
                        perfa = perfbt
                        dperfa = dperfbt
                        gX = gX_temp

                bma = b - a

                # FIND THE MINIMUM POINT
                if (perfa < perfb):
                    amin = a
                    minperf = perfa
                    dperfmin = dperfa
                    gX_1 = gX
                else:
                    amin = b
                    minperf = perfb
                    dperfmin = dperfb
                    gX_1 = gX_b

        else:  # NaNFlag
            minperf = perfa
            amin = a
            gX_1 = gX

        a = amin
        perf = minperf
        gX = gX_1

        # CHANGE INITIAL STEP SIZE TO PREVIOUS STEP
        delta = amin
        if delta < ta.delta:
            delta = ta.delta
        # We always update the tolerance.
        tol = delta/scale_tol
        retcode = [cnt1, cnt2, 0]

        return a, gX, perf, retcode, delta, tol

# helpers


def npToStr(W: ndarray, head: str = "", round=3, printOut=False):
    """ print NumPy-array as matrix (my vision) """

    def rep(char=' ', rep=1):
        i = 0
        str = ""
        while i < rep:
            str += char
            i += 1
        return str

    def getMaxItLen(_W: ndarray, r, t):
        i = 0
        max = 0
        while i < r:
            if t == 1:
                l = 1
            else:
                l = len(_W[i])
            ii = 0
            while ii < l:
                if t == 1:
                    _l = len(str(_W[i]))
                else:
                    if len(_W[i].shape) < 3:
                        _l = len(str(_W[i][ii]))
                    else:
                        _i = 0
                        _ll = _W[i].shape[0]
                        _l = 0
                        while _i < _ll:
                            _l += len(str(_W[i][ii][_i]))
                            _i += 1
                if _l > max:
                    max = _l
                ii += 1
            i += 1
        return max

    def makeRow(row: list, max, t):
        nonlocal rep
        i = 0
        if t == 1:
            l = 1
        else:
            l = len(row)
        _s = ""
        _g = " "
        _s += "["
        while i < l:
            _s += _g
            if t == 1:
                _v = str(row)
            else:
                if len(row.shape) < 3:
                    _v = str(row[i])
                else:
                    _i = 0
                    _ll = row[i].shape[0]
                    _v = "["
                    while _i < _ll:
                        _v += str(row[i][_i][0])
                        _v += " " if _i < _ll-1 else ""
                        _i += 1
                    _v += "]"
            _s += _v
            _l = len(_v)
            _a = max-_l
            _s += rep(rep=_a)
            i += 1
        _s += _g
        _s += "]"
        return _s

    _W = np.round(W.copy(), round)
    r = _W.shape[0]
    t = t = len(_W.shape)
    max = getMaxItLen(_W, r, t)
    hl = len(head)
    out = head
    i = 0
    while i < r:
        out += makeRow(_W[i], max, t)
        if i < r-1:
            out += "\n"
            out += rep(' ', hl)
        i += 1

    if printOut:
        print(out)

    return out


def progressBar(prg: int, _100perc: int, prefix: str = '', suffix: str = '',
                fill: str = '█', len=20, dec: int = 1):
    """
    Call in a loop to create terminal progress bar

    `prg`       -> current iteration \n
    `_100perc`  -> 100% value \n
    `prefix`    -> prefix string \n 
    `suffix`    -> suffix string \n
    `fill`      -> bar fill character \n
    `len`       -> visual length of the progress bar
    `dec`       -> decimals after dot (100.xxx%)
    """
    filledLength = 0
    percent = 0
    if _100perc > 0:
        percent = ("{0:." + str(dec) + "f}").format(100 *
                                                    (prg / float(_100perc)))
        filledLength = int(len * prg // _100perc)
    bar = fill * filledLength + '-' * (len - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='')


def fillRand(M: ndarray | list, seed: int | None = None):
    """
    Fill shaped like (m x n) `M`atrix with `float` [-1..1] random values \n
    note: `M<ndarray>` must be with `dtype=floatXXX`  \n
    `seed` = `None` -> the generator is initialized based on the system 
     time or entropy source
    """

    def rnd():
        v = np.random.random()
        if np.random.randint(1, 1000) % 2 == 0:
            v *= -1
        return v
    if seed is not None:
        np.random.seed(seed)

    if isinstance(M, list):
        m = len(M)
        i = 0
        while i < m:
            if isinstance(M[i], list):
                n = len(M[i])
                j = 0
                while j < n:
                    M[i][j] = rnd()
                    j += 1
            else:
                M[i] = rnd()
            i += 1
    else:
        if len(M.shape) > 1:
            m, n = M.shape
            i = 0
            while i < m:
                j = 0
                while j < n:
                    M[i, j] = rnd()
                    j += 1
                i += 1
        else:
            m = M.shape[0]
            i = 0
            while i < m:
                M[i] = rnd()
                i += 1


def getDim(M: ndarray, toStr: bool) -> tuple | str:
    """ Get dimension of the `M`atrix """

    if not toStr:
        return M.shape
    else:
        s = '('
        sz = len(M.shape)
        i = 0
        while i < sz:
            s += str(M.shape[i])
            if i < sz-1:
                s += 'x'
            i += 1
        s += ')'
        return s


def arrStrRepToList(arrStrRep: str, map=None) -> list:
    """
    Convert valid array string representation to `list`\n
    ex: something like this will work:
     '[[[[[[0],1,2]]]],1,2,3,[5,[[[[4]]]],6],7,7,[[[[1,[2]]]]]]' \n
    ---
    `arrStrRep`       -> array string representation to parse \n
    `map(curV)->newV` -> extern function to further value parsing
     ex:  s = [i:1234,s:String,f:3.14159265] (i-int,s-str,f-float,...)\n
    ---
    Note: the input string `arrStrRep` is not checked for errors
    """

    ret = []
    cur = ret
    stkI = -1
    stk = []
    i = 0
    _s = ''

    while i < len(arrStrRep):

        c = arrStrRep[i]

        if c == '[':

            if stkI >= 0:
                new = []
                cur.append(new)
                cur = new
            stkI += 1
            if stkI >= len(stk):
                stk.append(cur)
            else:
                stk[stkI] = cur

        elif c == ']':

            if _s != '':
                if map is not None:
                    extV = map(_s)
                    cur.append(extV)
                else:
                    cur.append(_s)
                _s = ''
            stkI -= 1
            if stkI >= 0:
                cur = stk[stkI]

        elif c == ',':

            if _s != '':
                if map is not None:
                    extV = map(_s)
                    cur.append(extV)
                else:
                    cur.append(_s)
                _s = ''

        else:
            if c != ' ':
                _s += c

        i += 1

    return ret


def npFromStr64(str, dtype, shape):
    """
    Reconstruct: String -> Bytes -> Array \n
    ( second part of npToStr64 )
    """
    npArr = np.frombuffer(base64.b64decode(str),
                          dtype=dtype).reshape(shape)
    return npArr


def npToStr64(arr) -> str:
    """ 
    Converts the array to raw bytes and then encodes 
    it into a Base64 string \n
    ( with preserving exact precision for save to file or dbase ... )
    """
    arrBytes = arr.tobytes()
    arrStr = base64.b64encode(arrBytes).decode('utf-8')
    return arrStr


class Col:
    """
    Colors for console
    use: print(f"{Col.WARNING}Warning: bla bla bla ...{Col.ENDC}")
    more here: https://en.wikipedia.org/wiki/ANSI_escape_code#Colors
    """
    # FG - foreground

    FGGRAY = '\033[90m'
    FGRED = '\033[91m'
    FGGREEN = '\033[92m'
    FGBLUE = '\033[94m'
    FGYELLOW = '\033[93m'
    FGMAGENTA = '\033[95m'
    FGCYAN = '\033[96m'

    # BG - background

    BGGRAY = '\033[00m'
    BGRED = '\033[101m'
    BGGREEN = '\033[102m'
    BGBLUE = '\033[104m'
    BGYELLOW = '\033[103m'
    BGMAGENTA = '\033[105m'
    BGCYAN = '\033[106m'

    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
