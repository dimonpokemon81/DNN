# ##################################################################### #
#                                                                       #
#  DNN_TA - 'D'ynamic 'N'eural 'N'etwork 'T'raining 'A'lgorithms        #
#                                                                       #                                                                   #
#  @author: Pisekov Dmitriy                                             #
#           dimonpokemon81 (github)                                     #
#           pisekovdmitriy@gmail.com                                    #
#                                                                       #                                                                       #
# ##################################################################### #

from abc import ABC, abstractmethod
from numpy import ndarray as ndarray
import numpy as np
import scipy.linalg as la  # (pip or pip3) install scipy
from functools import cmp_to_key
from DNN_F import Col as Col
from DNN_F import SFNC as SFNC

from typing import TYPE_CHECKING
if TYPE_CHECKING:  # fix: to get DNN-type here
    from DNN import DNN as DNN


class DNNTAError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class TAI(ABC):

    NOT_IMPL_METH = "[ TAI: Not implemented method in derived class ]"
    TO_DO = "[ The method is not implemented now ]"

    STT_INI = 0
    STT_PRC = 1
    STT_GOAL = 2
    STT_GRAD = 3
    STT_VALID = 4
    STT_EPOCH = 5
    STT_PERF_INF = 6
    STT_GRAD_INF = 7
    STT_TA_BRK = 8

    def sttToStr(self, stt, verb=False):
        s = '???'
        if stt == TAI.STT_PRC:
            s = "STT_PRC" if not verb else "[ STT_PRC ]: In progress"
        elif stt == TAI.STT_GOAL:
            s = "STT_GOAL" if not verb else "[ STT_GOAL ]: Goal was reached"
        elif stt == TAI.STT_GRAD:
            s = "STT_GRAD" if not verb else "[ STT_GRAD ]: Gradient limit was reached"
        elif stt == TAI.STT_VALID:
            s = "STT_VALID" if not verb else "[ STT_VALID ]: Validation limit was reached"
        elif stt == TAI.STT_EPOCH:
            s = "STT_EPOCH" if not verb else "[ STT_EPOCH ]: Maximum epoch was reached"
        elif stt == TAI.STT_PERF_INF:
            s = "STT_PERF_INF" if not verb else "[ STT_PERF_INF ]: Performance infinity was reached"
        elif stt == TAI.STT_GRAD_INF:
            s = "STT_GRAD_INF" if not verb else "[ STT_GRAD_INF ]: Gradient infinity was reached"
        elif stt == TAI.STT_TA_BRK:
            s = f"{Col.FGYELLOW}[ TAI.sttToStr ] You must override sttToStr(), " \
                f"if using [ STT_TA_BRK ]{Col.ENDC}"
        return s

    @abstractmethod
    def init():
        raise (TAI.NOT_IMPL_METH)

    @abstractmethod
    def next(k: int):
        raise (TAI.NOT_IMPL_METH)

    @abstractmethod
    def shortName():
        raise (TAI.NOT_IMPL_METH)

    def taSpecOut(self) -> str:
        """
        Specific to TA output string
        """
        return ""

    def get_gWb(self):
        """
        get the gradient for an external caller regardless
        of the implementation: RTRL, BPTT, other
        """
        raise (TAI.NOT_IMPL_METH)

    def setWb(self, X):
        """
        used by some algorithms in DNN_F
        """
        raise (TAI.NOT_IMPL_METH)


class TA:  # 'T'raining 'A'lgorithms

    class DRV:

        # --- RTRL/BPTT common local:

        # X - A layer is an 'input' layer if it has an input weight, or if it
        #     contains any delays in any of its weight matrices

        def _get_X(net: 'DNN') -> list:
            """ must be called first ( before all other get... ) """

            _X = []

            for lay in net._layers:
                lay._ta_drv_X = False
                for cnn in lay._cnn:
                    if cnn._isIW or cnn._hasDel:
                        _X.append(lay)
                        lay._ta_drv_X = True
                        break
            return _X

        def _is_X(lay) -> bool:
            return lay._ta_drv_X

        # U - A layer is an 'output' layer if its output will be compared to a target
        #     during training, or if it is connected to an 'input' layer through
        #     a matrix that has any delays associated with it

        def _get_U(net: 'DNN') -> list:
            """ must be called first ( before all other get... but after _get_X ) """

            #                       out
            #               II       ^      I
            #   .......      ........|.      .......
            #   '  X  '--d-->'  U(X)  '--d-->'  X  '
            #   '''''''   ^  ''''''''''.     '''''''
            #             'd''''''''''''
            #

            _U = []

            for lay in net._layers:
                if lay not in _U:
                    lay._ta_drv_U = False
                    # I
                    if TA.DRV._is_X(lay):
                        for cnn in lay._cnn:
                            if cnn._isIW == False and cnn._hasDel:
                                if cnn._cnnRef not in _U:
                                    _U.append(cnn._cnnRef)
                                cnn._cnnRef._ta_drv_U = True
                                break
                    # # II
                    if lay not in _U:
                        if lay._isOut:
                            _U.append(lay)
                            lay._ta_drv_U = True
                        else:
                            for cnn in lay._cnn:
                                if cnn._isIW == False:
                                    if cnn._hasDel and TA.DRV._is_X(cnn._cnnRef):
                                        _U.append(lay)
                                        lay._ta_drv_U = True
                                        break

            def pred(it1, it2):
                return 1 if it2._idx < it1._idx else -1
            _U.sort(key=cmp_to_key(pred))
            return _U

        def _is_U(lay) -> bool:
            return lay._ta_drv_U

        # 'S'imulation 'O'rder -> to obtain the correct network output
        # (This order need not be unique; there may be several valid simulation orders)

        def _get_SO(net: 'DNN'):
            """
            Returns Simulation Order (SO)
            """
            return net._SO

        # 'B'ack'P'ropagation 'O'rder -> In order to backpropagate the derivatives
        # for the gradient calculations, we must proceed in the opposite order

        def _get_BPO(net: 'DNN', _SO):
            """ you should call '_get_SO()', before """
            return _SO[::-1]

        # ->
        # X - vector that represents all of the network parameters (weights and biases)

        def _clc_Xv(net: 'DNN', rvr: bool = True, X=None):
            """
            Calculate parameter vector

            `rvr` -> reverse: place biases before 'W'
                      (to match with matlab)
            `X` -> external variable to fill [ opt ]
            """

            #   T     1   1       1    1      1   2       2
            #  x = [ w   w   ... w    b  ... b   w   ... b  ]
            #         11  12      S1R         S1  11      Sm

            # if 'rvr=true' [ b,w .... b,w..]

            # calculate 'n'
            if X is None:
                n = 0
                lay: DNN.LAY
                for lay in net._layers:
                    for cnn in lay._cnn:
                        n += lay._neuronN*cnn._W.shape[1]
                    if lay._noBias == False:
                        n += lay._neuronN
                # i skip transpose that in book
                X = np.zeros((n, 1))

            n = 0

            def fill_W():
                nonlocal n
                for cnn in lay._cnn:
                    j = 0
                    while j < cnn._W.shape[1]:
                        i = 0
                        while i < lay._neuronN:
                            X[n, 0] = cnn._W[i, j]
                            i += 1
                            n += 1
                        j += 1

            def fill_b():
                nonlocal n
                if lay._noBias:
                    return
                i = 0
                while i < lay._neuronN:
                    X[n, 0] = lay._b[i, 0]
                    n += 1
                    i += 1

            for lay in net._layers:
                if rvr:
                    fill_b()
                    fill_W()
                else:
                    fill_W()
                    fill_b()

            return X

        # ----------------------------- for further optimization

        # [ No delays (recurrent connections) AT ALL for now
        # [ opt:1 ]
        def _sim(net: 'DNN'):
            """
            `Simulate DNN-network`

            Perform the simulation and populate all internal working values
            """

            for lay in net._layers:
                lay._n = None

            for lay in net._SO:
                tot_n = None
                for cnn in lay._cnn:
                    ref = cnn._cnnRef
                    X = ref._inp if ref._type_id == 'IN' else ref._a
                    # Fast batch matrix multiplication:
                    # ex:  (45, 64) @ (5020, 64, 1) -> (5020, 45, 1)
                    n = cnn._W @ X
                    if tot_n is None:
                        tot_n = n
                    else:
                        tot_n += n
                if tot_n is not None:
                    if not lay._noBias:
                        lay._n = tot_n + lay._b
                    else:
                        lay._n = tot_n
                lay._a = lay._tf(lay._n)
                if lay._isOut:
                    lay._e = lay._target._trg - lay._a

        # [ opt:1 ]
        def _clc_perf(net: 'DNN') -> float:
            """
            `MSE = 1/Q ∑ (t - a)^2`

            return trainPrf, testPrf, validPrf
            """

            TA.DRV._sim(net)

            trainPrf = None
            testPrf = None
            validPrf = None

            def clc(rng):
                prf = 0
                for lay in net._layers:
                    if lay._isOut:
                        prf += (lay._e[rng] ** 2).sum()
                return prf / net._Ne

            if net._trainRng is not None:
                trainPrf = clc(net._trainRng)
            if net._testRng is not None:
                testPrf = clc(net._testRng)
            if net._validRng is not None:
                validPrf = clc(net._validRng)

            return trainPrf, testPrf, validPrf

        # ------------------------------

        def _clc_e(net: 'DNN', dim: int, e_buf: ndarray | None = None) -> ndarray:
            """
            Pack network output errors across all output layers into a single
            column vector of shape `(dim, 1)`, reusing `e_buf` if provided.
            """
            if e_buf is None or e_buf.shape != (dim, 1):
                e_buf = np.zeros((dim, 1), dtype=net._get_dtype())

            rng = net._trainRng
            Q = len(rng)
            tot_out = dim // Q

            # Create a 2D zero-copy view of e_buf
            e_view = e_buf.reshape(Q, tot_out)

            col = 0
            for lay in net._layers:
                if lay._isOut:
                    n_out = lay._neuronN
                    e_view[:, col:col + n_out] = lay._e[rng].reshape(Q, n_out)
                    col += n_out

            return e_buf

        def _updWb(net: 'DNN', dWb):
            """
            Updating the neural network's weights and biases by an
            amount `dWb`
                        1  1   2  2
            `dWb` -> [ b, w,  b, w, ... ]
            """

            offs = 0
            for lay in net._layers:
                # bias:
                if not lay._noBias:
                    n, m = lay._b.shape
                    sz = n*m
                    db = dWb[offs:offs+sz, :].reshape((n, m), order='F')
                    lay._b += db
                    offs += sz
                # weights:
                for l in lay._cnn:
                    n, m = l._W.shape
                    sz = n*m
                    dW = dWb[offs:offs+sz, :].reshape((n, m), order='F')
                    l._W += dW
                    offs += sz

        def _setWb(net: 'DNN', Wb):
            """
            Setting the neural network weights and biases to `Wb`
                       1  1   2  2
            `Wb` -> [ b, w,  b, w, ... ]
            """

            offs = 0
            for lay in net._layers:
                # bias:
                if not lay._noBias:
                    n, m = lay._b.shape
                    sz = n*m
                    b = Wb[offs:offs+sz, :].reshape((n, m), order='F')
                    lay._b = b
                    offs += sz
                # weights:
                for l in lay._cnn:
                    n, m = l._W.shape
                    sz = n*m
                    W = Wb[offs:offs+sz, :].reshape((n, m), order='F')
                    l._W = W
                    offs += sz

        #  b
        # L  - is the set of indices of layers that are directly connected backwards
        #  m   to layer 'm' and that contain no delays in the connection (2)

        def _get_L_b_m(net: 'DNN') -> list:

            #                    ......... m=2
            #               .....' LAY:W '         b
            #               |    '-------'        L = {2,3}
            #   m=1         |                      1
            #   .........   V    ......... m=3
            #   ' LAY:F '---'--<-' LAY:W '
            #   '-------'        '-------'
            #

            _L_b_m = []

            m = 0
            while (m < len(net._layers)):
                _L_b_m.append([])
                id = net._layers[m]._id
                _m = 0
                while (_m < len(net._layers)):
                    if _m != m:
                        for cnn in net._layers[_m]._cnn:
                            if cnn._isIW == False and cnn._id == id and \
                                    cnn._hasDel == False:
                                _L_b_m[m].append(net._layers[_m])
                    _m += 1
                m += 1
            return _L_b_m

        #  f
        # L  - is the set of indices of layers that directly connect
        #  m   forward to layer 'm' (with or without delay)

        def _get_L_f_m(net: 'DNN') -> list:

            #                    ......... m=2
            #               .....' LAY:F '         f
            #               d    '-------'        L = {1,2,3}
            #   m=1         |                      3
            #   .........   V    .......... m=3
            #   ' LAY:F '---'-->-' LAY:W F'.....
            #   '-------'     ^  '--------'    |
            #                 'd''''''''''''''''

            _L_f_m = []

            m = 0
            while (m < len(net._layers)):
                _L_f_m.append([])
                for cnn in net._layers[m]._cnn:
                    if cnn._isIW == False:
                        _L_f_m[m].append(cnn._cnnRef)
                m += 1
            return _L_f_m

        # DL  - is the set of all delays in the tapped delay line between
        #  ml   !Layer! 'm' and !Layer! 'l'

        def _get_DL__ml(net: 'DNN') -> list:

            #      m=1        m=2          m=3
            #      .......    .......      .......   DL_21 = {0}
            #  in->' LAY '--->' LAY '--d-->' LAY '   DL_32 = {d}, DL_33 = {d}
            #      '''''''    '''''''    ^ '''''''
            #                            '-d-----'

            _DL__ml = []

            m = 0
            while (m < len(net._layers)):
                _DL__ml.append([])
                for cnn in net._layers[m]._cnn:
                    if cnn._isIW == False:
                        _DL__ml[m].append(cnn)
                        pass
                m += 1
            return _DL__ml

        #  U
        # E(x) - The layers that have connections from 'output' layers
        #  LW    through a non-zero delay (d!=[0])
        #
        #  or  - set contains all of the output layers that connect
        #        to a specified layer (which will always be an input layer)
        #        with at least some nonzero delay

        def _get_E_U_LW(net: 'DNN') -> list:

            #                        U
            #                    ......... m=2
            #               .....' LAY:F '         U
            #               d    '-------'        L (3) {2,3} (!1 since no delay
            #   m=1         |        U             LW             and not U )
            #   .........   V    .......... m=3
            #   ' LAY:F '---'-->-' LAY:W F'.....
            #   '-------'     ^  '--------'    |
            #                 'd''''''''''''''''

            _E_U_LW = []

            m = 0
            while (m < len(net._layers)):
                _E_U_LW.append([])
                for cnn in net._layers[m]._cnn:
                    if not cnn._isIW:
                        if TA.DRV._is_U(cnn._cnnRef) and cnn._hasDel:
                            _E_U_LW[m].append(cnn._cnnRef)
                m += 1
            return _E_U_LW

        #  X
        # E(m) - The layers that connect to 'input' layers
        #  LW    through a non-zero delay (d!=[0])

        def _get_E_X_LW(net: 'DNN') -> list:

            #   m=1  ANY             X,U
            #   .........        .......... m=2    X
            #   ' LAY:F '---d-->-' LAY:W F'.....  L (2) {1,2}
            #   '-------'     ^  '--------'    |   LM
            #                 'd''''''''''''''''

            _E_X_LW = [[] for _ in range(len(net._layers))]

            m = 0
            while (m < len(net._layers)):
                lay = net._layers[m]
                for cnn in lay._cnn:
                    if not cnn._isIW and cnn._hasDel:
                        if TA.DRV._is_X(cnn._cnnRef):
                            _E_X_LW[m].append(cnn._cnnRef)
                        elif TA.DRV._is_X(lay):
                            _E_X_LW[cnn._cnnRef._idx].append(lay)
                m += 1

            return _E_X_LW

        # DL   - set of all delays in the tapped delay line between
        #   x,u'                           layer 'l' and layer 'u''

        def get_DL__xu_():
            pass

        # BP_PATH -  set of all available path from
        #      o,u   'output'(with targets) layers to 'u'

        # find end-to-end paths without(or with) delays from
        # 'o'(outputs with targets) to 'u'
        def _get_BP_PATH__ou(net: 'DNN', U, L_f_m, skipDel=True,
                             prnt=False) -> list:

            def _prnt():
                for x in out:
                    if x is not None:
                        for y in x:
                            s = ""
                            for p in y:
                                s += p._id
                                s += "->"
                            print(s[:-2])

            out = [[] for _ in range(len(net._layers))]
            lay: 'DNN.LAY'

            # find all output layers with target
            tLs = []
            for lay in net._layers:
                if lay._isOut and lay._target is not None:
                    tLs.append(lay)

            paths = [None] * len(net._layers)
            STK = [None] * len(net._layers)

            for u in U:

                # find all backward paths to 'u' from
                # 'output' layers

                for tL in tLs:

                    if u == tL:  # u = target u
                        out[u._idx].append([u])
                        break

                    lfm = L_f_m[tL._idx]
                    I = 0
                    pI = 0
                    paths[pI] = tL
                    sz = len(lfm)
                    i = 0

                    while i < sz:

                        cur = lfm[i]
                        up = False
                        skip = False

                        if skipDel:
                            #              V''prv    cur <-!d- prv
                            if cur != paths[pI]:
                                for cnn in paths[pI]._cnn:
                                    if cnn._cnnRef == cur:
                                        if cnn._hasDel:
                                            skip = True  # [ skip with delay ]
                                        break
                        if skip:
                            pass
                        elif cur == u:
                            pI += 1
                            paths[pI] = cur
                            up = True
                            #
                            out[u._idx].append(
                                [x for x in paths if x is not None])
                            #
                            paths[pI] = None
                            pI -= 1
                        else:
                            # skip self-backward and recurrent connection layers
                            if cur._idx < paths[pI]._idx and len(L_f_m[cur._idx]) > 0:
                                pass  # ^-- prv
                                # go in:
                                STK[I] = [lfm, i, sz, cur]
                                I += 1
                                lfm = L_f_m[cur._idx]
                                sz = len(lfm)
                                i = 0
                                pI += 1
                                paths[pI] = cur
                                continue
                            else:
                                up = True
                        i += 1
                        # go out:
                        if I > 0:
                            if i >= sz or up:
                                while True:
                                    I -= 1
                                    lfm = STK[I][0]
                                    i = STK[I][1]
                                    sz = STK[I][2]
                                    cur = STK[I][3]
                                    paths[pI] = None
                                    pI -= 1
                                    i += 1
                                    if i < sz or I == 0:
                                        break
                                continue
            if prnt:
                _prnt()

            return out

        # find end-to-end paths without(or with) delays from 'u' to 'm'
        def _get_BP_PATH__um(net: 'DNN', u, m, L_f_m,
                             skipDel=True, prnt=False) -> list:

            def _prnt():
                for x in out:
                    s = ""
                    for p in x:
                        s += p._id
                        s += "->"
                    print(s[:-2])

            if u == m:
                return [[u]]

            out = []
            paths = [None] * len(net._layers)
            STK = [None] * len(net._layers)

            lfm = L_f_m[u._idx]
            I = 0
            pI = 0
            paths[pI] = u
            sz = len(lfm)
            i = 0

            while i < sz:

                cur = lfm[i]
                up = False
                skip = False
                #              V''prv    cur <-!d- prv
                if cur != paths[pI]:
                    for cnn in paths[pI]._cnn:
                        if cnn._cnnRef == cur:
                            if cnn._hasDel and skipDel:
                                skip = True  # [ skip with delay ]
                            break
                if skip:
                    pass
                elif cur == m:
                    pI += 1
                    paths[pI] = cur
                    up = True
                    #
                    out.append(
                        [x for x in paths if x is not None])
                    #
                    paths[pI] = None
                    pI -= 1
                else:
                    # skip self-backward connection layers
                    _lfm = L_f_m[cur._idx]
                    if len(_lfm) > 0:
                        if lfm != _lfm:
                            # go in:
                            STK[I] = [lfm, i, sz, cur]
                            I += 1
                            lfm = _lfm
                            sz = len(lfm)
                            i = 0
                            pI += 1
                            paths[pI] = cur
                            continue
                i += 1
                # go out:
                if I > 0:
                    if i >= sz or up:
                        while True:
                            I -= 1
                            lfm = STK[I][0]
                            i = STK[I][1]
                            sz = STK[I][2]
                            cur = STK[I][3]
                            paths[pI] = None
                            pI -= 1
                            i += 1
                            if i < sz or I == 0:
                                break
                        continue
            if prnt:
                _prnt()

            return out

        # get 'LW' between x,u (looking in x._cnn)
        def _getLW(x, u, off=0) -> ndarray | None:

            #  ex:               off: 0 1 2
            #   d = len(del) = 3 ex: [3,4,5]
            #     _inN
            #  S | * *   * *   * * |    row = S
            #  V | * *   * *   * * |    col = _inN * d = 6
            #      0->   1->   2->
            #

            for cnn in x._cnn:
                if cnn._id == u._id:
                    if cnn._hasDel:
                        n = off*cnn._inN
                        return cnn._W[:, n:n+cnn._inN]
                    else:
                        return cnn._W
            return None

        # get da ( with respect to delay )
        def _get_da(u, ml, cnn, t) -> ndarray | None:

            if t < 1:
                return None

            if cnn._hasDel:
                d = cnn._delay
                _delN = len(d)
                m = 0
                n = 0
                slc = 0
                _q = 0
                da = None
                for _d in d:
                    _q = t-_d
                    if _q >= 0:
                        _da = u._ta_drv_da_u_dx[_q].get(ml)
                        if _da is not None:
                            if da is None:
                                m, n = _da.shape
                                da = np.zeros((m, _delN*n,),
                                              dtype=u._get_dtype())
                            da[:, slc*n:slc*n+n] = _da  # [ need check ]
                        else:
                            return None
                    slc += 1
                return da
            else:
                return u._ta_drv_da_u_dx[t].get(ml)

        # calculate explicit derivative of 'F'
        def _clc_deF_au(m, t, BP_PATH__ou, considerPauses=False) -> ndarray:

            #      e
            #     d F      term in eq(14.20)p(536)
            #   -------
            #         u
            #    da(t)
            #

            paths = BP_PATH__ou[m._idx]
            def_au = 0
            outLay = None
            fillZeroes = False

            for p in paths:

                if outLay != p[0]:
                    outLay = p[0]
                    # (I)
                    e = outLay._e[t]
                    # d^e F / da^o(t) = 2 * e(t) (o-output)
                    S = 2 * e

                s = S
                i = 1
                while i < len(p):
                    lay = p[i]
                    # (II)
                    lay1 = p[i - 1]
                    # Apply Fn of the upstream layer lay1 before crossing W^T
                    # to lay
                    Fn1 = TA.DRV._clcFn(lay1, t)
                    W = TA.DRV._getLW(lay1, lay, 0).transpose()
                    # ------------- control
                    #
                    # if met any delay on path -> mark that
                    # return must be filling with zeroes, but not break
                    if not fillZeroes and considerPauses:
                        for cnn in lay1._cnn:
                            if cnn._id == lay._id:
                                if cnn._hasDel:
                                    fillZeroes = True
                    s = W.dot(Fn1.dot(s))
                    i += 1
                #
                def_au += s

            if fillZeroes:
                # zero-filling happens here, since proper
                # dimensions are required
                def_au.fill(0)

            return def_au

        # calculate derivative with respect to 'n'
        def _clcFn(u, t=0) -> ndarray:

            #   .u  u
            #   F (n )
            #
            #   Fn = F'( n ) -> see (11.34) NND:p368
            #

            return u._tf(u._n[t], drv=True)

        # calculate sensitivities backward through the network
        # between 'u'->'m'  [ no delay(can be 'with' for tests) paths ]
        def _clcS_um(net: 'DNN', u, m, t, L_f_m,
                     CCH_P=None, skipDel=True) -> ndarray | None:

            #  usual backprop:
            #
            #  m  .m   m    m+1 T   m+1
            # s = F'( n )( W   ) * s  ,  m = M-1,...,2,1
            #
            #  i use: (they similar if transpose)
            #
            #   m     m+1  m+1  .m   m
            #  s = [ s    W   ] F ( n )
            #
            #  from 'u' to 'm'
            #

            if CCH_P is not None:
                path = CCH_P.get(f'{u._idx+1}_{m._idx+1}')
            if CCH_P is None or path is None:
                path = TA.DRV._get_BP_PATH__um(net, u, m, L_f_m, skipDel)

            if len(path) == 0:
                return None
            else:
                if CCH_P is not None:
                    CCH_P[f'{u._idx+1}_{m._idx+1}'] = path

            S = 0
            for p in path:
                sz = len(p)
                s = TA.DRV._clcFn(u, t)
                i = 1
                while i < sz:
                    cur = p[i]
                    prv = p[i-1]
                    for cnn in prv._cnn:
                        if cnn._cnnRef == cur:
                            LW = cnn._W
                            break
                    Fn = TA.DRV._clcFn(cur, t)
                    s = (s.dot(LW)).dot(Fn)
                    i += 1
                s += S
                S = s

            return s

        # calculate sensitivities backward through the network
        # between 'o'->'m'  [ 'o' - output with targets ]
        def _clcS_mo(m, t, BP_PATH__ou) -> ndarray | None:

            # [ can work on delay paths too ]

            #  usual backprop:
            #
            #  m  .m   m    m+1 T   m+1
            # s = F'( n )( W   ) * s  ,  m = M-1,...,2,1
            #

            S = 0
            s = 0
            for p in BP_PATH__ou[m._idx]:
                sz = len(p)
                s = TA.DRV._clcFn(p[0], t)
                i = 1
                while i < sz:
                    cur = p[i]
                    prv = p[i-1]
                    LW = TA.DRV._getLW(prv, cur, 0).transpose()
                    Fn = TA.DRV._clcFn(cur, t)
                    s = -(Fn.dot(LW)).dot(s)
                    i += 1
                s += S
                S = s

            return s

        # check for common errors
        def _checkForErr(net: 'DNN'):

            # - at least one output layer with targets
            hasTrg = False
            for lay in net._layers:
                if lay._isOut and lay._target is not None:
                    hasTrg = True
                    break
            if not hasTrg:
                TA._raiseException(f"[ TA.DRV ]: there are no layers with targets "
                                   "[ hint: recheck the 'DNN' for target values ]")

        # get x - size  ( all weights and biases )
        def _getXsz(lls: list):
            """
            `lls`: U or net._layers lists
            """

            tot = 0
            for lay in lls:
                for cnn in lay._cnn:
                    tot += cnn._W.shape[0] * cnn._W.shape[1]
                if not lay._noBias:
                    tot += lay._b.shape[0] * lay._b.shape[1]
            return tot

        def __prntSet(arr, head='', delay=False):
            s = f'{head}: ' if head != '' else ''
            s += '{ '
            if len(arr) > 0:
                for idx, it in enumerate(arr):
                    if isinstance(it, list):
                        if len(it) > 0:
                            s += f'{idx+1}:'+'{'
                            for _idx, _it in enumerate(it):
                                if not delay:
                                    s += f'{_it._idx+1}'
                                else:
                                    s += f'{_it._cnnRef._idx+1}:{_it._delay}'
                                if (_idx < len(it)-1):
                                    s += ','
                            s += '}'
                        else:
                            s += f"{idx+1}:" + "{}"
                        if (idx < len(arr)-1):
                            s += ' '
                    else:
                        s += f'{it._idx+1}'
                        if (idx < len(arr)-1):
                            s += ','
                s += ' }'
            else:
                s += '{} }'
            print(s)

        # --- RTRL/BPTT public:

        def prntStates(net: 'DNN'):

            print("\n--- --- --- --- [ TA - states ]\n")

            TA.DRV.__prntSet(TA.DRV._get_X(net),
                             'X')
            TA.DRV.__prntSet(TA.DRV._get_U(net),
                             'U')
            SO = TA.DRV._get_SO(net)
            TA.DRV.__prntSet(SO, 'SO')
            TA.DRV.__prntSet(TA.DRV._get_BPO(net, SO),
                             'BPO')
            TA.DRV.__prntSet(TA.DRV._get_L_f_m(net),
                             'L_f_m')
            TA.DRV.__prntSet(TA.DRV._get_L_b_m(net),
                             'L_b_m')
            TA.DRV.__prntSet(TA.DRV._get_DL__ml(net),
                             'DL__ml', True)
            TA.DRV.__prntSet(TA.DRV._get_E_U_LW(net),
                             'E_U_LW')
            TA.DRV.__prntSet(TA.DRV._get_E_X_LW(net),
                             'E_X_LW')
            xsz = TA.DRV._getXsz(net._layers)
            print(f"net-x: {xsz}")
            print("\n--- --- --- ---")

        def testDrv(net: 'DNN', tol: float | None = None,
                    eps: float = 1e-7) -> bool:
            """
            Verify analytical and numerical derivative consistency across all
            dynamic network derivative engines (`RTRL`, `BPTT`, and `Jacobian`).

            Each reported check isolates a specific part of the derivative pipeline:

              1. `|RTRL.gWb - BPTT.gWb|` (Forward-in-time RTRL vs. Backward-in-time BPTT)
                 - Meaning: Verifies that forward sensitivity accumulation (`da(t)/dx`)
                   and backward sensitivity propagation (`dF/da(t)`) produce identical
                   negative performance gradients (`-dF/dx`).
                 - Catches: Missing delay paths, wrong tapped-delay indexing, layer
                   ordering bugs (`SO`/`BPO`), or asymmetric handling of skip/feedback
                   connections between RTRL and BPTT.

              2. `|RTRL.gWb - J_grad|` (RTRL gradient vs. Jacobian-derived gradient)
                 - Meaning: Verifies that the per-timestep output Jacobian `J = da/dx`
                   contracted with the error vector (`2 * (J @ e) / Ne`) matches the
                   direct scalar objective gradient from `RTRL.gWb()`.
                 - Catches: Output neuron packing/ordering errors, Fortran vs. C
                   reshaping mismatches, or `Ne` normalization discrepancies.

              3. `|BPTT.gWb - J_grad|` (BPTT gradient vs. Jacobian-derived gradient)
                 - Meaning: Cross-checks backward-mode gradient accumulation against
                   forward-mode Jacobian contraction across all output layers and steps.
                 - Catches: Multi-output summation bugs or transpose errors in `BPTT`.

              4. `|BPTT.gWb - Num_grad|` (Analytical gradient vs. Finite-Difference slope)
                 - Meaning: Perturbs each weight and bias individually by `±eps` and
                   evaluates the true central finite-difference slope of `net.clcPerf()`:
                   `-(F(x + eps) - F(x - eps)) / (2 * eps)`.
                 - Catches: Any mismatch between the analytical derivative formulas and
                   the actual forward simulation (`_sim` / `_drvSimNext`), activation
                   derivatives (`drv=True`), or MSE scaling (`1 / Ne`).

            ---
            `net` -> Target `DNN` network instance (static or dynamic with delays). \n

            `tol` -> Maximum allowed absolute error between analytical derivatives.
              Defaults to `1e-10` for `float64` and `1e-5` for `float32`. \n

            `eps` -> Perturbation step size (ε) used for central finite-difference
              numerical differentiation (default: `1e-7`). \n

            `return` -> `True` if all four checks pass within tolerance, `False` otherwise.
            """
            is_f32 = (net._get_dtype() == np.float32)
            if tol is None:
                tol = 1e-5 if is_f32 else 1e-10
            num_tol = 1e-3 if is_f32 else 1e-7

            RTRL = TA.DRV.RTRL(net)
            bptt = TA.DRV.BPTT(net)

            g_RTRL = RTRL.gWb()
            g_bptt = bptt.gWb()

            J = RTRL.jacob()
            Ne = J.shape[1]
            e = TA.DRV._clc_e(net, Ne)
            g_jac = (2.0 * (J @ e)) / Ne

            # central finite-difference numerical gradient check: -dF/dx
            Wb_orig = TA.DRV._clc_Xv(net)
            g_num = np.zeros_like(Wb_orig, dtype=net._get_dtype())
            Wb_pert = Wb_orig.copy()

            for i in range(Wb_orig.shape[0]):
                orig_val = Wb_orig[i, 0]

                Wb_pert[i, 0] = orig_val + eps
                TA.DRV._setWb(net, Wb_pert)
                f_plus, _, _ = net.clcPerf()

                Wb_pert[i, 0] = orig_val - eps
                TA.DRV._setWb(net, Wb_pert)
                f_minus, _, _ = net.clcPerf()

                g_num[i, 0] = -(f_plus - f_minus) / (2.0 * eps)
                Wb_pert[i, 0] = orig_val

            # restore original weights and simulation state
            TA.DRV._setWb(net, Wb_orig)
            net.clcPerf()

            diff_rb = float(np.max(np.abs(g_RTRL - g_bptt)))
            diff_rj = float(np.max(np.abs(g_RTRL - g_jac)))
            diff_bj = float(np.max(np.abs(g_bptt - g_jac)))
            diff_bn = float(np.max(np.abs(g_bptt - g_num)))

            def fmt(val, t):
                c = Col.FGGREEN if val <= t else Col.FGRED
                return f"{c}{val:.6e}{Col.ENDC}"

            print("\n--- --- --- --- [ TA.DRV - gradient / jacobian check ]\n")
            print(f"Max diff |RTRL.gWb - BPTT.gWb|:  {fmt(diff_rb, tol)}")
            print(f"Max diff |RTRL.gWb - J_grad|:    {fmt(diff_rj, tol)}")
            print(f"Max diff |BPTT.gWb - J_grad|:    {fmt(diff_bj, tol)}")
            print(f"Max diff |BPTT.gWb - Num_grad|:  {fmt(diff_bn, num_tol)}")
            print("\n--- --- --- ---")

            return (diff_rb <= tol and diff_rj <= tol and
                    diff_bj <= tol and diff_bn <= num_tol)

        class RTRL:  # 'R'eal-'T'ime 'R'ecurrent 'L'earning
            """
            Real-Time Recurrent Learning (RTRL) is an online gradient-descent
            algorithm used to train recurrent neural networks (RNNs) by
            updating weights at every time step
            """

            def __init__(self, net: 'DNN'):

                self.__net = net
                TA.DRV._checkForErr(net)
                self.__SO = TA.DRV._get_SO(net)
                self.__BPO = TA.DRV._get_BPO(net, self.__SO)
                self.__X = TA.DRV._get_X(net)
                self.__U = TA.DRV._get_U(net)
                self.__L_b_m = TA.DRV._get_L_b_m(net)
                self.__L_f_m = TA.DRV._get_L_f_m(net)
                self.__E_U_LW = TA.DRV._get_E_U_LW(net)
                self.__DL__ml = TA.DRV._get_DL__ml(net)
                self.__BP_PATH__ou = TA.DRV.\
                    _get_BP_PATH__ou(net,
                                     self.__U,
                                     self.__L_f_m, False)
                self.__dtype = net._get_dtype()
                # [ always train range only ]
                self.__rng = self.__net._trainRng
                self.__szX = TA.DRV._getXsz(net._layers)
                self._Q = len(self.__rng)
                # gWb
                self.__dX = None
                # jacob
                self.__J = None

            def gWb(self, rng: str = 'train') -> ndarray:
                """
                note: Slower than TA.DRV.BPTT.gWb, but requires less memory
                """

                Q = self._Q

                # find maximum delay to size the rolling buffer
                max_d = 0
                for lay in self.__net._layers:
                    for cnn in lay._cnn:
                        if cnn._hasDel and len(cnn._delay) > 0:
                            m_d = max(cnn._delay)
                            if m_d > max_d:
                                max_d = m_d
                buf_len = max_d + 1

                # allocate only 'buf_len' slots instead of 'Q' slots
                for u in self.__U:
                    u._ta_drv_da_u_dx = [{} for _ in range(buf_len)]
                    u._ta_drv_dea_u = {}

                self.__net._drvSimReset(self.__rng)

                if self.__dX is None:
                    self.__dX = np.zeros((self.__szX, 1), self.__dtype)
                else:
                    self.__dX.fill(0)

                t = 0
                while t < Q:  # I

                    self.__net._drvSimNext(t, self.__rng, True)
                    cur_idx = t % buf_len

                    # Clear the reused buffer slot for the current time step
                    for u in self.__U:
                        u._ta_drv_da_u_dx[cur_idx].clear()

                    #  X
                    # E(u) - set containing the input layers that have a     ◜ ux        ◝
                    #  S     nonzero sensitivity with a specified layer 'u' |  S ≠ 0 (x∊X) |
                    #                                                        ◟           ◞

                    #
                    # E(u) - set containing the layers that have a           ◜ ux          ◝
                    #  S     nonzero sensitivity with a specified layer 'u' |  S ≠ 0 (x∊ANY) |
                    #                                                        ◟             ◞

                    #  b                                                     ◜        [2]        ◝
                    # L    - is the set of indices of layers that are       |  m     /    b        |
                    #  m     directly connected backwards to layer 'm'      | [1]<-!d    L = {2,3} |
                    #        (or to which layer m connects forward)         |        \    1        |
                    #        and that contain !no delays! in the connection |         [3]          |
                    #                                                        ◟                   ◞

                    E_X_S_u = [[] for _ in range(len(self.__net._layers))]
                    E_S_u = [[] for _ in range(len(self.__net._layers))]
                    U_ = []
                    S = {}

                    for m in self.__BPO:
                        for u in U_:
                            itc = [x for x in E_S_u[u._idx]
                                   if x in self.__L_b_m[m._idx]]
                            if len(itc) > 0:
                                _S = 0
                                for l in itc:
                                    s = S[f'{u._idx+1}_{l._idx+1}']
                                    LW = TA.DRV._getLW(l, m, 0)
                                    _S += s.dot(LW)
                                S[f'{u._idx+1}_{m._idx+1}'] = _S.dot(
                                    TA.DRV._clcFn(m, t))
                                E_S_u[u._idx].insert(0, m)
                                if m in self.__X:
                                    E_X_S_u[u._idx].insert(0, m)
                        if m in self.__U:
                            S[f'{m._idx+1}_{m._idx+1}'] = TA.DRV._clcFn(m, t)
                            U_.insert(0, m)
                            E_S_u[m._idx].insert(0, m)
                            if m in self.__X:
                                E_X_S_u[m._idx].insert(0, m)

                    #
                    # Compute Explicit/Total Derivatives:
                    #
                    for u in self.__SO:  # IV
                        if u._ta_drv_U:
                            u._ta_drv_dea_u.clear()
                            for m in self.__SO:  # V
                                _S = S.get(f'{u._idx+1}_{m._idx+1}')
                                if _S is not None:
                                    for l in m._cnn:
                                        if l._isIW:
                                            #
                                            #    e u
                                            #   d a (t)             l      T     um
                                            #  ---------------- = [p (t-d)]  ⊗ S(t)
                                            #          ml    T
                                            #   dvec(IW  (d))
                                            #
                                            p = l._get_p(t, self.__rng)
                                            u._ta_drv_dea_u[f'iw_{m._idx+1}_'
                                                            f'{l._cnnRef._idx+1}'] =\
                                                np.kron(p, _S)
                                        else:
                                            #
                                            #    e u
                                            #   d a (t)             l      T     um
                                            #  ---------------- = [a (t-d)]  ⊗ S(t)
                                            #          ml    T
                                            #   dvec(LW  (d))
                                            #
                                            a = l._get_a(t)
                                            u._ta_drv_dea_u[f'lw_{m._idx+1}_'
                                                            f'{l._cnnRef._idx+1}'] =\
                                                np.kron(a, _S)
                                    #
                                    #    e u
                                    #   d a(t)      um
                                    #  --------- = S(t)
                                    #      m T
                                    #   d(b )
                                    #
                                    if not m._noBias:
                                        u._ta_drv_dea_u[f'b_{m._idx+1}'] = _S
                            #
                            #                     I       II        III
                            #     u       e u                                      u'
                            #   da(t)    d a(t)      ux                   xu'    da(t-d)
                            #  ------ = ------- + ∑ S(t)   ∑         ∑  LW(d) x ---------
                            #     T        T         x         u                     T
                            #   dx       dx       x∊E(u)   u'∊E(x)   d∊DL(u)       dx
                            #                        s         lw        xu'
                            #

                            # Collect ALL parameter keys 'de' affecting layer 'u'—both direct/zero-delay
                            # keys in `u._ta_drv_dea_u` AND delayed-only keys from `u'._ta_drv_da_u_dx[t-d]`.
                            # Why: If a layer's parameters only reach 'u' through a delayed connection
                            # (e.g., L8 -> L9(d=1) -> L10 in Hagan Fig. P14.2), its zero-delay sensitivity
                            # S^{u,m}(t) is None, so those keys are absent from `u._ta_drv_dea_u` and
                            # would otherwise be skipped during recursive RTRL propagation.
                            all_de_keys = set(u._ta_drv_dea_u.keys())
                            for x in E_X_S_u[u._idx]:
                                for u_ in self.__E_U_LW[x._idx]:
                                    for d in self.__DL__ml[x._idx]:
                                        if d._cnnRef._idx == u_._idx and d._hasDel:
                                            for _d in d._delay:
                                                if t - _d >= 0:
                                                    prev_idx = (
                                                        t - _d) % buf_len
                                                    all_de_keys.update(
                                                        u_._ta_drv_da_u_dx[prev_idx].keys())

                            for de in all_de_keys:
                                _de = u._ta_drv_dea_u.get(de, 0)
                                sum0 = 0
                                for x in E_X_S_u[u._idx]:  # I
                                    _S = S.get(f'{u._idx+1}_{x._idx+1}')
                                    sum1 = None
                                    if _S is not None:
                                        for u_ in self.__E_U_LW[x._idx]:  # II
                                            for d in self.__DL__ml[x._idx]:  # III
                                                if d._cnnRef._idx == u_._idx and d._hasDel:
                                                    for off, _d in enumerate(d._delay):
                                                        if t-_d >= 0:
                                                            prev_idx = (
                                                                t - _d) % buf_len
                                                            # da(t-d)/dx
                                                            da = u_._ta_drv_da_u_dx[prev_idx].get(
                                                                de)
                                                            if da is not None:
                                                                # LW(d)
                                                                LW = TA.DRV._getLW(
                                                                    x, u_, off)
                                                                # [LW(d)xda(t-d)/dx + ..]
                                                                if sum1 is None:
                                                                    sum1 = LW.dot(
                                                                        da)
                                                                else:
                                                                    sum1 += LW.dot(da)
                                                            else:
                                                                continue
                                    if sum1 is not None:
                                        # S*[LW(d)xda(t-d)/dx + ..] + S*[LW(d)xda(t-d)/dx + ..]
                                        sum0 += _S.dot(sum1)
                                #
                                u._ta_drv_da_u_dx[cur_idx][de] = _de + sum0

                    # Compute Gradients:

                    #                  ◜      u    T    e  ◝
                    #   dF     Q      |  |  da(t) |    d F   |
                    #  ---- =  ∑   ∑  |  | ------ | x -----  |
                    #   dx    t=1 u∊U |  |    T   |     u    |
                    #                 |  |  dx    |   da(t)  |
                    #                  ◟                   ◞
                    #
                    p = 0
                    for m in self.__net._layers:
                        # m-bias:
                        if not m._noBias:
                            id = f"b_{m._idx+1}"
                            df = 0
                            for u in self.__U:  # II
                                da = u._ta_drv_da_u_dx[cur_idx].get(id)
                                if da is not None:
                                    deF_dau = TA.DRV._clc_deF_au(
                                        u, t, self.__BP_PATH__ou, True)
                                    df += (da.transpose()).dot(deF_dau)
                                else:
                                    pass
                            szDf = df.shape[0] * df.shape[1]
                            self.__dX[p:p+szDf, :] += df
                            p += szDf
                        # m-connections:
                        for cnn in m._cnn:
                            if cnn._isIW:
                                id = f"iw_{m._idx+1}_{cnn._cnnRef._idx+1}"
                            else:
                                id = f"lw_{m._idx+1}_{cnn._cnnRef._idx+1}"
                            df = 0
                            for u in self.__U:  # II
                                da = u._ta_drv_da_u_dx[cur_idx].get(id)
                                if da is not None:
                                    deF_dau = TA.DRV._clc_deF_au(
                                        u, t, self.__BP_PATH__ou, True)
                                    df += (da.transpose()).dot(deF_dau)
                                else:
                                    pass
                            szDf = df.shape[0] * df.shape[1]
                            df = df.flatten('F').reshape((szDf, 1))
                            self.__dX[p:p+szDf, :] += df
                            p += szDf

                    t += 1

                return self.__dX/self.__net._Ne

            def jacob(self, rng: str = 'train') -> ndarray:
                """
                Jacobians (derivatives of network outputs with respect to
                 network weights) are used for Gauss–Newton, Levenberg–Marquardt
                """

                Q = self._Q

                # find maximum delay to size the rolling buffer
                max_d = 0
                for lay in self.__net._layers:
                    for cnn in lay._cnn:
                        if cnn._hasDel and len(cnn._delay) > 0:
                            m_d = max(cnn._delay)
                            if m_d > max_d:
                                max_d = m_d
                buf_len = max_d + 1

                # allocate only 'buf_len' slots instead of 'Q' slots
                for u in self.__U:
                    u._ta_drv_da_u_dx = [{} for _ in range(buf_len)]
                    u._ta_drv_dea_u = {}

                self.__net._drvSimReset(self.__rng)

                # count total output neurons across all output layers
                out_layers = [lay for lay in self.__net._layers if lay._isOut]
                tot_out_neurons = sum(lay._neuronN for lay in out_layers)
                colJ = Q * tot_out_neurons

                if self.__J is None or self.__J.shape != (self.__szX, colJ):
                    self.__J = np.zeros((self.__szX, colJ), dtype=self.__dtype)
                else:
                    self.__J.fill(0)

                t = 0
                while t < Q:  # I

                    self.__net._drvSimNext(t, self.__rng, True)
                    cur_idx = t % buf_len

                    # clear the reused buffer slot for the current time step
                    for u in self.__U:
                        u._ta_drv_da_u_dx[cur_idx].clear()

                    #  X
                    # E(u) - set containing the input layers that have a     ◜ ux        ◝
                    #  S     nonzero sensitivity with a specified layer 'u' |  S ≠ 0 (x∊X) |
                    #                                                        ◟           ◞

                    #
                    # E(u) - set containing the layers that have a           ◜ ux          ◝
                    #  S     nonzero sensitivity with a specified layer 'u' |  S ≠ 0 (x∊ANY) |
                    #                                                        ◟             ◞

                    #  b                                                     ◜        [2]        ◝
                    # L    - is the set of indices of layers that are       |  m     /    b        |
                    #  m     directly connected backwards to layer 'm'      | [1]<-!d    L = {2,3} |
                    #        (or to which layer m connects forward)         |        \    1        |
                    #        and that contain !no delays! in the connection |         [3]          |
                    #                                                        ◟                   ◞

                    E_X_S_u = [[] for _ in range(len(self.__net._layers))]
                    E_S_u = [[] for _ in range(len(self.__net._layers))]
                    U_ = []
                    S = {}

                    for m in self.__BPO:
                        for u in U_:
                            itc = [x for x in E_S_u[u._idx]
                                   if x in self.__L_b_m[m._idx]]
                            if len(itc) > 0:
                                _S = 0
                                for l in itc:
                                    s = S[f'{u._idx+1}_{l._idx+1}']
                                    LW = TA.DRV._getLW(l, m, 0)
                                    _S += s.dot(LW)
                                S[f'{u._idx+1}_{m._idx+1}'] = _S.dot(
                                    TA.DRV._clcFn(m, t))
                                E_S_u[u._idx].insert(0, m)
                                if m in self.__X:
                                    E_X_S_u[u._idx].insert(0, m)
                        if m in self.__U:
                            S[f'{m._idx+1}_{m._idx+1}'] = TA.DRV._clcFn(m, t)
                            U_.insert(0, m)
                            E_S_u[m._idx].insert(0, m)
                            if m in self.__X:
                                E_X_S_u[m._idx].insert(0, m)

                    #
                    # Compute Explicit/Total Derivatives:
                    #
                    for u in self.__SO:  # IV
                        if u._ta_drv_U:
                            u._ta_drv_dea_u.clear()
                            for m in self.__SO:  # V
                                _S = S.get(f'{u._idx+1}_{m._idx+1}')
                                if _S is not None:
                                    for l in m._cnn:
                                        if l._isIW:
                                            #
                                            #    e u
                                            #   d a (t)             l      T     um
                                            #  ---------------- = [p (t-d)]  ⊗ S(t)
                                            #          ml    T
                                            #   dvec(IW  (d))
                                            #
                                            p = l._get_p(t, self.__rng)
                                            u._ta_drv_dea_u[f'iw_{m._idx+1}_'
                                                            f'{l._cnnRef._idx+1}'] =\
                                                np.kron(p, _S)
                                        else:
                                            #
                                            #    e u
                                            #   d a (t)             l      T     um
                                            #  ---------------- = [a (t-d)]  ⊗ S(t)
                                            #          ml    T
                                            #   dvec(LW  (d))
                                            #
                                            a = l._get_a(t)
                                            u._ta_drv_dea_u[f'lw_{m._idx+1}_'
                                                            f'{l._cnnRef._idx+1}'] =\
                                                np.kron(a, _S)
                                    #
                                    #    e u
                                    #   d a(t)      um
                                    #  --------- = S(t)
                                    #      m T
                                    #   d(b )
                                    #
                                    if not m._noBias:
                                        u._ta_drv_dea_u[f'b_{m._idx+1}'] = _S

                            #                     I       II        III
                            #     u       e u                                      u'
                            #   da(t)    d a(t)      ux                   xu'    da(t-d)
                            #  ------ = ------- + ∑ S(t)   ∑         ∑  LW(d) x ---------
                            #     T        T         x         u                     T
                            #   dx       dx       x∊E(u)   u'∊E(x)   d∊DL(u)       dx
                            #                        s         lw        xu'
                            #

                            all_de_keys = set(u._ta_drv_dea_u.keys())
                            for x in E_X_S_u[u._idx]:
                                for u_ in self.__E_U_LW[x._idx]:
                                    for d in self.__DL__ml[x._idx]:
                                        if d._cnnRef._idx == u_._idx and d._hasDel:
                                            for _d in d._delay:
                                                if t - _d >= 0:
                                                    prev_idx = (
                                                        t - _d) % buf_len
                                                    all_de_keys.update(
                                                        u_._ta_drv_da_u_dx[prev_idx].keys())

                            for de in all_de_keys:
                                _de = u._ta_drv_dea_u.get(de, 0)
                                sum0 = 0
                                for x in E_X_S_u[u._idx]:  # I
                                    _S = S.get(f'{u._idx+1}_{x._idx+1}')
                                    sum1 = None
                                    if _S is not None:
                                        for u_ in self.__E_U_LW[x._idx]:  # II
                                            for d in self.__DL__ml[x._idx]:  # III
                                                if d._cnnRef._idx == u_._idx and d._hasDel:
                                                    for off, _d in enumerate(d._delay):
                                                        if t-_d >= 0:
                                                            prev_idx = (
                                                                t - _d) % buf_len
                                                            # da(t-d)/dx
                                                            da = u_._ta_drv_da_u_dx[prev_idx].get(
                                                                de)
                                                            if da is not None:
                                                                # LW(d)
                                                                LW = TA.DRV._getLW(
                                                                    x, u_, off)
                                                                # [LW(d)xda(t-d)/dx + ..]
                                                                if sum1 is None:
                                                                    sum1 = LW.dot(
                                                                        da)
                                                                else:
                                                                    sum1 += LW.dot(da)
                                                            else:
                                                                continue
                                    if sum1 is not None:
                                        # S*[LW(d)xda(t-d)/dx + ..] + S*[LW(d)xda(t-d)/dx + ..]
                                        sum0 += _S.dot(sum1)
                                #
                                u._ta_drv_da_u_dx[cur_idx][de] = _de + sum0
                    #
                    # Populate Jacobian columns for time step t
                    # each row of 'da' corresponds to one output neuron in 'u'
                    col_offset = t * tot_out_neurons
                    for u in out_layers:
                        n_out = u._neuronN
                        row_offset = 0
                        for m in self.__net._layers:
                            # m-bias:
                            if not m._noBias:
                                b_id = f"b_{m._idx+1}"
                                sz = m._b.shape[0] * m._b.shape[1]
                                da = u._ta_drv_da_u_dx[cur_idx].get(b_id)
                                if da is not None:
                                    # da shape: (n_out, sz) -> transpose to (sz, n_out)
                                    self.__J[row_offset:row_offset+sz,
                                             col_offset:col_offset+n_out] = da.T
                                row_offset += sz

                            # m-connections:
                            for cnn in m._cnn:
                                if cnn._isIW:
                                    w_id = f"iw_{m._idx+1}_{cnn._cnnRef._idx+1}"
                                else:
                                    w_id = f"lw_{m._idx+1}_{cnn._cnnRef._idx+1}"
                                sz = cnn._W.shape[0] * cnn._W.shape[1]
                                da = u._ta_drv_da_u_dx[cur_idx].get(w_id)
                                if da is not None:
                                    # np.kron(inp, _S) already orders columns in Fortran order
                                    # da shape: (n_out, sz) -> transpose to (sz, n_out)
                                    self.__J[row_offset:row_offset+sz,
                                             col_offset:col_offset+n_out] = da.T
                                row_offset += sz

                        col_offset += n_out

                    t += 1

                return self.__J

        class BPTT:  # 'B'ack'P'ropagation-'T'hrough-'T'ime
            """
            Backpropagation-Through-Time Gradient (BPTT) used to train recurrent
            neural networks (RNNs) by processes data forward in time and computing
            gradients backward
            """

            def __init__(self, net: 'DNN'):

                self.__net = net
                TA.DRV._checkForErr(net)
                # [ not used directly, but required ]
                self.__SO = TA.DRV._get_SO(net)
                self.__BPO = TA.DRV._get_BPO(net, self.__SO)
                # [ not used directly, but required ]
                self.__X = TA.DRV._get_X(net)
                self.__U = TA.DRV._get_U(net)
                self.__L_f_m = TA.DRV._get_L_f_m(net)
                self.__L_b_m = TA.DRV._get_L_b_m(net)
                self.__E_X_LW = TA.DRV._get_E_X_LW(net)
                self.__DL__ml = TA.DRV._get_DL__ml(net)
                self.__BP_PATH__ou = TA.DRV._get_BP_PATH__ou(net, self.__U,
                                                             self.__L_f_m, False)
                self.__dtype = net._get_dtype()
                # [ always train range only ]
                self.__rng = self.__net._trainRng
                self.__szX = TA.DRV._getXsz(net._layers)
                self.__dX = np.zeros((self.__szX, 1), self.__dtype)
                self.__Q = len(self.__rng)

            def gWb(self) -> ndarray:

                Q = self.__Q
                D = [{} for _ in range(Q)]
                S = [{} for _ in range(Q)]
                for u in self.__U:
                    u._ta_drv_dF_dau = [0 for _ in range(Q)]
                self.__net._drvSimReset(self.__rng)
                t = 0
                while t < Q:
                    self.__net._drvSimNext(t, self.__rng)
                    t += 1

                t = Q-1
                while t >= 0:

                    #  U
                    # E(x) - set contains output layers that have            ◜ ux        ◝
                    #  S     a nonzero sensitivity with input layer 'x'     |  S ≠ 0 (u∊U) |
                    #                                                        ◟           ◞

                    #
                    # E(u) - set contains the layers that have a             ◜ ux          ◝
                    #  S     nonzero sensitivity with a specified layer 'u' |  S ≠ 0 (x∊ANY) |
                    #                                                        ◟             ◞

                    #  b                                                     ◜        [2]        ◝
                    # L    - is the set of indices of layers that are       |  m     /    b        |
                    #  m     directly connected backwards to layer 'm'      | [1]<-!d    L = {2,3} |
                    #        (or to which layer m connects forward)         |        \    1        |
                    #        and that contain !no delays! in the connection |         [3]          |
                    #                                                        ◟                   ◞

                    E_U_S_x = [[] for _ in range(len(self.__net._layers))]
                    E_S_u = [[] for _ in range(len(self.__net._layers))]
                    U_ = []

                    for m in self.__BPO:

                        for u in U_:
                            itc = [x for x in E_S_u[u._idx]
                                   if x in self.__L_b_m[m._idx]]
                            if len(itc) > 0:
                                _S = 0
                                for l in itc:
                                    s = S[t][f'{u._idx+1}_{l._idx+1}']
                                    LW = TA.DRV._getLW(l, m, 0)
                                    _S += s.dot(LW)
                                S[t][f'{u._idx+1}_{m._idx+1}'] = _S.dot(
                                    TA.DRV._clcFn(m, t))
                                E_S_u[u._idx].insert(0, m)
                                E_U_S_x[m._idx].insert(0, u)

                        if m in self.__U:
                            S[t][f'{m._idx+1}_{m._idx+1}'] = TA.DRV._clcFn(
                                m, t)
                            U_.insert(0, m)
                            E_S_u[m._idx].insert(0, m)
                            E_U_S_x[m._idx].insert(0, m)

                    #
                    #              e      I       II         III
                    #     dF      d F                xu  T             u'x  T       dF
                    #   ----- = ------- + ∑       ∑ LW(d)  x  ∑       s(t+d)  x  -------
                    #     u        u         x                    u                 u'
                    #   da(t)    da(t)    x∊E(u)  d∊DL(u)     u'∊E(x)             da(t+d)
                    #                        LW      xu           s
                    #
                    for u in self.__BPO:
                        if u._ta_drv_U:
                            deF_dau = TA.DRV._clc_deF_au(u, t, self.__BP_PATH__ou,
                                                         True)
                            sum1 = 0
                            sum2 = 0
                            for x in self.__E_X_LW[u._idx]:  # I
                                for d in self.__DL__ml[x._idx]:
                                    if d._cnnRef._idx == u._idx and d._hasDel:
                                        sum2 = 0
                                        for off, _d in enumerate(d._delay):  # II
                                            if t+_d < Q:
                                                #   T
                                                # LW(d)
                                                LW = TA.DRV._getLW(
                                                    x, u, off).transpose()
                                                sum3 = 0
                                                for u_ in E_U_S_x[x._idx]:  # III
                                                    dF_dau = u_._ta_drv_dF_dau[t+_d]
                                                    if not isinstance(dF_dau, int):
                                                        _S = S[t+_d].get(
                                                            f'{u_._idx+1}_{x._idx+1}')\
                                                            .transpose()
                                                        #   T
                                                        # [S(t+d)xdF/da(t+d)+ ..]
                                                        sum3 += _S.dot(dF_dau)
                                                #   T     T
                                                # LW(d)*[S(t+d)xdF/da(t+d) + ..]
                                                if not isinstance(sum3, int):
                                                    sum2 += LW.dot(sum3)
                                            else:
                                                u._ta_drv_dF_dau[t] = 0
                                #   T     T                             T     T
                                # LW(d)*[S(t+d)xdF/da(t+d) + ..] + .. LW(0)*[SxdF/da + ..]
                                if not isinstance(sum2, int):
                                    sum1 += sum2
                            #
                            u._ta_drv_dF_dau[t] = deF_dau + sum1

                    #
                    #   m             um    T    dF
                    #  d(t) = ∑     [ S(t) ]  x -----
                    #             u               u
                    #          u∊E(m)           da(t)
                    #             s
                    #
                    for m in self.__net._layers:
                        tot = 0
                        for u in E_U_S_x[m._idx]:
                            _S = S[t].get(f'{u._idx+1}_{m._idx+1}')\
                                .transpose()
                            dF_dau = u._ta_drv_dF_dau[t]
                            _d = D[t].get(f'{m._idx+1}')
                            if _d is None:
                                D[t][f'{m._idx+1}'] = _S.dot(dF_dau)
                            else:
                                _d += _S.dot(dF_dau)
                            tot += 1

                    t -= 1

                #
                #     dF      Q   m        l      T
                #  -------- = ∑  d(t) x [ a(t-d) ]
                #      ml    t=1
                #   dLW(d)
                #
                #     dF      Q   m        l      T
                #  -------- = ∑  d(t) x [ p(t-d) ]
                #      ml    t=1
                #   dIW(d)
                #
                #   dF    Q   m
                #  ---- = ∑  d(t)
                #     m  t=1
                #   db
                #
                self.__dX.fill(0)
                szDf = 0
                p = 0
                for m in self.__net._layers:
                    # bias:
                    if not m._noBias:
                        df = 0
                        t = 0
                        while t < Q:
                            df += D[t][f'{m._idx+1}']
                            t += 1
                        szDf = df.shape[0] * df.shape[1]
                        self.__dX[p:p+szDf, :] += df
                        p += szDf
                    # connections:
                    for l in m._cnn:
                        df = 0
                        t = 0
                        while t < Q:
                            if l._isIW:
                                df += (D[t]
                                       [f'{m._idx+1}'].dot(l._get_p(t, self.__rng)))
                            else:
                                df += (D[t]
                                       [f'{m._idx+1}'].dot(l._get_a(t)))
                            t += 1
                        szDf = df.shape[0] * df.shape[1]
                        df = df.flatten('F').reshape((szDf, 1))
                        self.__dX[p:p+szDf, :] += df
                        p += szDf

                return self.__dX/self.__net._Ne

    # 'S'tandard 'G'radient 'D'escent Methods
    class SGD:
        """
        'S'tandard 'G'radient 'D'escent Methods
        """

        # 'B'asic 'G'radient 'D'escent [ NND:p:287 ]
        class BGD(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         lr: float = 0.01,  # α
                         goal: float = 1e-4,
                         min_grad: float = 1e-05,
                         max_fail: int | None = None):
                """
                'B'asic 'G'radient 'D'escent \n
                Updates weights purely along the negative performance gradient
                [ matlab: 'traingd' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `lr`(α) -> The standard learning rate. Setting this too high causes
                  instability, while setting it too low yields incredibly slow convergence. \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """
                self.epoch = epoch
                self.lr = lr
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__bptt = None
                self.__gWb = None

            # public:

            def shortName(self):
                return "TA.SGD.BGD (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.__net = net
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()
                grad = float(np.linalg.norm(self.__gWb))
                #
                infoStr = f"lr: {self.lr}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, trainPrf, testPrf, validPrf, grad, \
                    None, None, infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                #                                (gWb)
                #  x   = x  - α*g  ,   where g  = ∇F( x = x )   (page:287)
                #   k+1   k      k            k            k
                #
                #  k -> current epoch
                #  x -> vector of all biases and weigths
                #  ( order: [ bias(m=0) weights(m=0) bias(m=1) weights(m=1) .... ] )
                #  m -> layer in net._layers
                #

                dWb = self.__gWb * self.lr
                TA.DRV._updWb(self.__net, dWb)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()  # nxt
                grad = float(np.linalg.norm(self.__gWb))

                return stt, trainPrf, testPrf, validPrf, grad, None

        # 'G'radient 'D'escent with 'M'omentum [ NND:p:421,440 ]
        class GDM(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         lr: float = 0.01,  # α
                         mc: float = 0.9,   # γ
                         goal: float = 1e-4,
                         min_grad: float = 1e-05,
                         max_fail: int | None = None):
                """
                'G'radient 'D'escent with 'M'omentum \n

                Adds a momentum constant to bypass local minima and damp oscillations
                [ matlab: 'traingdm' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `lr`(α) -> The standard learning rate. Setting this too high causes
                  instability, while setting it too low yields incredibly slow convergence. \n

                `mc`(γ) -> Momentum constant, is a numerical parameter that controls
                        how much the current weight update depends on the previous
                        weight update.

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """

                self.epoch = epoch
                self.lr = lr
                self.mc = mc
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__bptt = None
                self.__gWb = None
                self.__dWb = None

            # public:

            def shortName(self):
                return "TA.SGD.GDM (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.__net = net
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()
                self.__dWb = self.__gWb*self.lr
                grad = float(np.linalg.norm(self.__gWb))
                #
                infoStr = f"lr: {self.lr}\n"\
                          f"mc: {self.mc}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, trainPrf, testPrf, validPrf, grad, \
                    None, None, infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                #                       .. '+' is used here to match MATLAB
                #                       |
                #     m          m      V          m  m-1 T
                #   ΔW (k) = γ*ΔW (k-1) - (1-γ)*α*s (a   )      [ NND:p:423]
                #                       |
                #     m          m      v          m
                #   Δb (k) = γ*Δb (k-1) - (1-γ)*α*s
                #
                #   k -> current epoch
                #   m -> layer in net._layers
                #
                #   here:
                #
                #      m          m
                #   ΔWb (k) = γ*ΔWb (k-1) + (1-γ)*gWb(k)
                #                                           m=0    m+1   M-1
                #   Wb -> is vector of biases and weights [ b, W, b, W, .... ]
                #
                #

                self.__dWb = self.mc*self.__dWb + \
                    (1-self.mc)*self.lr*self.__gWb
                TA.DRV._updWb(self.__net, self.__dWb)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()

                self.__gWb = self.__bptt.gWb()  # nxt
                grad = float(np.linalg.norm(self.__gWb))

                return stt, trainPrf, testPrf, validPrf, grad, None

        # 'G'radient 'D'escent with 'M'omentum & 'A'daptive
        #  Learning Rate [ NND:p:424,440 ]
        class GDMA(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         lr: float = 0.01,            # α
                         lr_inc: float = 1.05,        # η
                         lr_dec: float = 0.7,         # ρ
                         max_perf_inc: float = 1.04,  # ζ
                         mc: float = 0,               # γ
                         goal: float = 1e-4,
                         min_grad: float = 1e-05,
                         max_fail: int | None = None):
                """
                'G'radient 'D'escent with 'M'omentum & 'A'daptive Learning Rate

                Automatically scales the learning rate up or down depending on performance
                [ matlab: 'traingda' (mc=0) ]

                IF `mc` is not `0` combines both momentum and step-size adjustments
                  for a more stable gradient descent
                [ matlab: 'traingdx' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `lr`(α) -> The standard learning rate (α). Setting this too high causes
                  instability, while setting it too low yields incredibly slow
                  convergence. \n

                `lr_inc`(η) -> Ratio to increase learning rate

                `lr_dec`(ρ) -> Ratio to decrease learning rate

                `max_perf_inc`(ζ) -> Maximum performance increase

                `mc`(γ) -> Momentum constant, is a numerical parameter that controls
                  how much the current weight update depends on the previous
                  weight update.

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """

                self.epoch = epoch
                self.lr = lr
                self.__prc_lr = lr
                self.lr_inc = lr_inc
                self.lr_dec = lr_dec
                self.max_perf_inc = max_perf_inc
                self.mc = mc
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__bptt = None
                self.__dWb_prv = None
                self.__gWb = None
                self.__grad = None
                self.__trainPrf = None
                self.__testPrf = None
                self.__validPrf = None

            # public:

            def shortName(self):
                return "TA.SGD.GDMA (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.__net = net
                self.__prc_lr = self.lr
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                self.__trainPrf, self.__testPrf, \
                    self.__validPrf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()
                self.__dWb_prv = self.__gWb*self.lr
                self.__grad = float(np.linalg.norm(self.__gWb))
                #
                infoStr = f"lr: {self.lr}\n"\
                          f"lr_inc: {self.lr_inc}\n"\
                          f"lr_dec: {self.lr_dec}\n"\
                          f"max_perf_inc: {self.max_perf_inc}\n"\
                          f"mc: {self.mc}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__trainPrf, self.__testPrf, \
                    self.__validPrf, self.__grad, [
                        'α'], [self.__prc_lr], infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                # 1. If the squared error (over the entire training set) increases by more
                #    than some set percentage ζ (typically one to five percent) after a
                #    weight update, then the weight update is discarded, the learning rate
                #    is multiplied by some factor ρ < 1 , and the momentum coefficient γ
                #    (if it is used) is set to zero.
                #
                # 2. If the squared error decreases after a weight update, then the weight
                #    update is accepted and the learning rate is multiplied by some factor
                #    η > 1. If γ has been previously set to zero, it is reset to its
                #    original value.
                #
                # 3. If the squared error increases by less than ζ , then the weight update
                #    is accepted but the learning rate and the momentum coefficient γ
                #    are unchanged

                dWb = self.mc * self.__dWb_prv + \
                    (1-self.mc) * self.__prc_lr * self.__gWb
                TA.DRV._updWb(self.__net, dWb)
                trainPrf2, testPrf2, validPrf2 = self.__net.clcPerf()

                keepChange = (trainPrf2/self.__trainPrf) <= self.max_perf_inc

                if not keepChange:  # 1.
                    TA.DRV._updWb(self.__net, -dWb)  # update is discarded
                    self.__prc_lr = self.__prc_lr * self.lr_dec
                    self.__dWb_prv = self.__prc_lr * self.__gWb
                else:
                    if trainPrf2 < self.__trainPrf:  # 2.
                        self.__prc_lr = self.__prc_lr * self.lr_inc
                    # 3.
                    self.__trainPrf = trainPrf2
                    self.__testPrf = testPrf2
                    self.__validPrf = validPrf2
                    self.__dWb_prv = dWb
                    self.__gWb = self.__bptt.gWb()
                    self.__grad = float(np.linalg.norm(self.__gWb))

                return stt, self.__trainPrf, self.__testPrf, \
                    self.__validPrf, self.__grad, [self.__prc_lr]

            def taSpecOut(self) -> str:
                return f"lr: {self.__prc_lr}"

        # 'R'esilient 'B'ack'P'ropagation
        class RBP(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         delt_inc: float = 1.2,
                         delt_dec: float = 0.5,
                         delta_0: float = 0.07,
                         delta_max: float = 50.0,
                         goal: float = 0,
                         min_grad: float = 1e-05,
                         max_fail: int | None = None):
                """
                'R'esilient 'B'ack'P'ropagation

                Ignores the magnitude of the gradient entirely, adjusting weights based
                only on the derivative's mathematical sign (+ or -).
                Extremely useful for sigmoid-heavy networks
                [ matlab: 'trainrp' (not in NND) ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `delt_inc` -> Increment to weight change \n

                `delt_dec` -> Decrement to weight change \n

                `delta_0` -> Initial weight change \n

                `delta_max` -> Maximum weight change \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """
                self.epoch = epoch
                self.delt_inc = delt_inc
                self.delt_dec = delt_dec
                self.delta_0 = delta_0
                self.delta_max = delta_max
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__bptt = None
                self.__gWb = None
                self.__gWb_old = None
                self.__grad = None
                self.__deltaWb = None
                self.__deltaMax = None

            # public:

            def shortName(self):
                return "TA.SGD.RBP (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.__net = net
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()
                self.__gWb_old = self.__gWb.copy()
                self.__deltaWb = self.delta_0 * np.ones(self.__gWb.shape,
                                                        dtype=net._get_dtype())
                self.__deltaMax = self.delta_max * np.ones(self.__gWb.shape,
                                                           dtype=net._get_dtype())
                self.__grad = float(np.linalg.norm(self.__gWb))
                #
                infoStr = f"delt_inc: {self.delt_inc}\n"\
                          f"delt_dec: {self.delt_dec}\n"\
                          f"delta_0: {self.delta_0}\n"\
                          f"delta_max: {self.delta_max}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, trainPrf, testPrf, validPrf, self.__grad, \
                    None, None, infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                ggWb = self.__gWb*self.__gWb_old
                self.__deltaWb = ((ggWb > 0)*self.delt_inc + (ggWb < 0)*self.delt_dec +
                                  (ggWb == 0)) * self.__deltaWb
                self.__deltaWb = np.minimum(self.__deltaWb, self.__deltaMax)
                dWb = self.__deltaWb*np.sign(self.__gWb)
                self.__gWb_old = self.__gWb.copy()

                TA.DRV._updWb(self.__net, dWb)
                trainPrf, testPrf, validPrf = self.__net.clcPerf()

                self.__gWb = self.__bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gWb))

                return stt, trainPrf, testPrf, validPrf, self.__grad, None

    # 'N'umerical 'O'ptimization
    class NO:
        """
        'N'umerical 'O'ptimization
        """

        # 'L'evenberg-'M'arquardt   [ NND:p:431,443 ]
        class LM(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         mu: float = 0.001,    # μ
                         mu_dec: float = 0.1,
                         mu_inc: float = 10,
                         mu_max: float = 1e10,
                         goal: float = 1e-4,
                         min_grad: float = 1e-07,
                         max_fail: int | None = None):
                """
                'L'evenberg-'M'arquardt \n
                A highly robust iterative optimization technique specifically
                designed to solve nonlinear least-squares problems.

                This algorithm has the very useful feature that as `mu` is increased it
                approaches the steepest descent algorithm with small learning rate, while
                as `mu` is decreased to zero the algorithm becomes Gauss-Newton

                The key drawback of the 'LM' algorithm is the storage requirement. The
                algorithm must store the approximate Hessian matrix 'J.T*J' . This is an 'n x n'
                matrix, where 'n' is the number of parameters (weights and biases) in the
                network.

                [ matlab: 'trainlm' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `mu` -> Initial `mu` (μ) \n

                `mu_dec` -> `mu` Decrease factor \n

                `mu_inc` -> `mu` Increase factor \n

                `mu_max` -> Maximum `mu` \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """
                self.epoch = epoch
                self.mu = mu
                self.__mu_prc = mu
                self.mu_dec = mu_dec
                self.mu_inc = mu_inc
                self.mu_max = mu_max
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__RTRL = None
                self.__e = None
                self.__I = None
                self.__JJ = None
                self.__Je = None
                self.__Ne = None
                self.__trainPrf = None
                self.__testPrf = None
                self.__validPrf = None
                self.__grad = None

            def init(self, net: 'DNN'):
                self.__net = net
                self.__mu_prc = self.mu
                stt = TAI.STT_INI
                self.__RTRL = TA.DRV.RTRL(net)
                self.__trainPrf, self.__testPrf, \
                    self.__validPrf = self.__net.clcPerf()
                J = self.__RTRL.jacob()
                self.__Ne = J.shape[1]
                self.__JJ = (J @ J.T) / self.__Ne
                self.__e = TA.DRV._clc_e(self.__net, self.__Ne, self.__e)
                self.__Je = -(J @ self.__e) / self.__Ne
                self.__grad = float(2.0 * np.linalg.norm(self.__Je))
                self.__I = np.identity(self.__JJ.shape[0],
                                       dtype=self.__net._get_dtype())
                #
                infoStr = f"mu: {self.mu}\n"\
                          f"mu_dec: {self.mu_dec}\n"\
                          f"mu_inc: {self.mu_inc}\n"\
                          f"mu_max: {self.mu_max}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__trainPrf, self.__testPrf, \
                    self.__validPrf, self.__grad, ['μ'], [self.mu], infoStr

            # public:

            def shortName(self):
                return "TA.NO.LM (TA.DRV.RTRL.jacob)"

            def next(self, k: int):

                stt = TAI.STT_PRC

                #  I   Present all inputs to the network and compute         <------.
                #      the corresponding network outputs                            |
                #  II  Compute the Jacobian matrices: J,JJ,Je                       |
                #  III Solve Eq. (12.32) to obtain 'Δx'.     <----------------------|--.
                #  IV  Recompute the sum of squared errors using 'x_k+Δx'.          |  |
                #      a. If this new sum of squares is smaller than that           |  |
                #         computed in step I, then divide 'μ' by 'θ' ,              |  |
                #         let 'x_k+1=x_k+Δx' and go back to step I -----------------'  |
                #      b. If the sum of squares is not                                 |
                #         reduced, then multiply 'μ' by 'θ' and go back to step III ---'
                #
                #           T             -1  T
                #  Δx = -[ J(x)J(x) + μ*I ]  J (x)(v)     (12.32) (book)
                #             k   k    k         k  k
                #
                #  here: (equal to book)                                 ( '\' matlab eq. )
                #                                                       ... x=la.solve(A,b)
                #               T      -1                      'A'      V 'b'
                #  Δx = -[ J * J + μ*I ]  J * e     -->   -[ JJ + μ*I ] \ Je
                #           k   k   k      k   k               k   k        k
                #

                while True:

                    if self.__mu_prc > self.mu_max:
                        stt = TAI.STT_TA_BRK
                        return stt, self.__trainPrf, self.__testPrf, \
                            self.__validPrf, self.__grad, [self.__mu_prc]

                    # III
                    A = self.__JJ + self.__I*self.__mu_prc

                    flag_inv = True
                    try:
                        dWb = -(la.solve(A, self.__Je, assume_a='pos'))
                    except la.LinAlgError:
                        flag_inv = False

                    if flag_inv and np.all(np.isfinite(dWb)):
                        TA.DRV._updWb(self.__net, dWb)
                        perf2, testPrf2, validPrf2 = self.__net.clcPerf()

                        if perf2 < self.__trainPrf:  # IV.a -> I, II
                            self.__mu_prc = max(
                                self.__mu_prc*self.mu_dec, 1e-20)
                            self.__trainPrf = perf2
                            self.__testPrf = testPrf2
                            self.__validPrf = validPrf2
                            break
                        else:                           # IV.b -> III
                            # update is discarded
                            TA.DRV._updWb(self.__net, -dWb)

                    self.__mu_prc = self.__mu_prc*self.mu_inc

                # II (for next step)
                J = self.__RTRL.jacob()
                self.__JJ = (J@J.T) / self.__Ne
                self.__e = TA.DRV._clc_e(self.__net, self.__Ne, self.__e)
                self.__Je = -(J @ self.__e) / self.__Ne
                self.__grad = float(2.0 * np.linalg.norm(self.__Je))

                return stt, self.__trainPrf, self.__testPrf, \
                    self.__validPrf, self.__grad, [self.__mu_prc]

            def taSpecOut(self) -> str:
                return f"mu: {self.__mu_prc}" if self.__mu_prc < self.mu_max \
                    else f"mu: {Col.FGYELLOW}{self.__mu_prc}{Col.ENDC}"

            def sttToStr(self, stt, verb=False):
                if stt == TAI.STT_TA_BRK:
                    return "STT_MU" if not verb else \
                        "[ STT_MU ]: Maximum 'mu' was reached"
                else:
                    return super().sttToStr(stt, verb)

        # 'B'ayesian 'R'egularization
        class BR(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         mu: float = 0.005,    # μ
                         mu_dec: float = 0.1,
                         mu_inc: float = 10,
                         mu_max: float = 1e10,
                         goal: float = 1e-4,
                         min_grad: float = 1e-07,
                         max_fail: int | None = None):
                """
                'B'ayesian 'R'egularization is a network training algorithm that updates
                weight and bias values according to Levenberg-Marquardt optimization
                to minimize a combination of squared errors and weights.

                It is specifically designed to produce networks that generalize well and
                resist overfitting, even when datasets are small, noisy, or lack sufficient
                validation data.

                [ matlab: 'trainbr' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `mu` -> Initial `mu` (μ) \n

                `mu_dec` -> `mu` Decrease factor \n

                `mu_inc` -> `mu` Increase factor \n

                `mu_max` -> Maximum `mu` \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """
                self.epoch = epoch
                self.mu = mu
                self.__mu_prc = mu
                self.mu_dec = mu_dec
                self.mu_inc = mu_inc
                self.mu_max = mu_max
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__RTRL = None
                self.__e = None
                self.__I = None
                self.__JJ = None
                self.__Je = None
                self.__Ne = None
                self.__testPrf = None
                self.__validPrf = None
                self.__grad = None

                # perfomance
                #
                #  F = α*E_w + β*E_d  (1)
                #
                self.__perf = 0

                # all weights and biases
                self.__X = None

                # number of weights and biases (X)
                self.__NX = 0

                # regularization parameter controlling the emphasis placed on
                # minimizing network weights
                #       γ
                #  α = ---      (2)
                #      2E_w
                #
                self.__alph = 0

                # regularization parameter that controls the penalty or emphasis
                # placed on minimizing the training data errors (E_d)
                #
                #      Q - γ
                #  β = -----    (3)
                #      2E_d
                #
                self.__beta = 0

                # represents the effective number of parameters (weights and biases)
                # in the neural network at training epoch k
                #                     -1
                #  γ = N - 2α * trace(H )  (4)
                #
                self.__gamK = 0

                # The sum of squared parameters (weights and biases)
                #
                #        1   N   2
                #  E_w = - * ∑  X
                #        2   i=1 i
                #
                self.__ssX = 0

                # stands for the Sum of Squared Errors
                #
                #        1   N          2
                #  E_d = - * ∑ ( t - a )
                #        2   i=1  i   i
                #
                self.__xsE = 0

            # public:

            def shortName(self):
                return "TA.NO.BR (TA.DRV.RTRL.jacob)"

            def init(self, net: 'DNN'):
                self.__net = net
                self.__mu_prc = self.mu
                stt = TAI.STT_INI
                self.__RTRL = TA.DRV.RTRL(net)
                self.__xsE, self.__testPrf, \
                    self.__validPrf = self.__net.clcPerf()
                J = self.__RTRL.jacob()
                self.__Ne = J.shape[1]
                self.__JJ = (J@J.T) / self.__Ne
                self.__e = TA.DRV._clc_e(self.__net, self.__Ne, self.__e)
                self.__Je = -(J@self.__e) / self.__Ne
                self.__grad = float(2.0 * np.linalg.norm(self.__Je))
                self.__I = np.identity(self.__JJ.shape[0],
                                       dtype=self.__net._get_dtype())
                # 0:
                self.__NX = TA.DRV._getXsz(self.__net._layers)
                self.__gamK = float(self.__NX)
                if self.__xsE == 0:
                    self.__beta = 1.0
                else:
                    self.__beta = (self.__Ne-self.__gamK)/(2.0*self.__xsE)
                if self.__beta <= 0:
                    self.__beta = 1.0

                self.__X = TA.DRV._clc_Xv(self.__net, X=self.__X)
                self.__ssX = float(self.__X.T@self.__X)
                self.__alph = self.__gamK/(2.0*self.__ssX)
                self.__perf = self.__beta*self.__xsE + self.__alph*self.__ssX
                #
                infoStr = f"mu: {self.mu}\n"\
                          f"mu_dec: {self.mu_dec}\n"\
                          f"mu_inc: {self.mu_inc}\n"\
                          f"mu_max: {self.mu_max}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__xsE, self.__testPrf, \
                    self.__validPrf, self.__grad, \
                    ['μ', 'ssX', 'gamK'], \
                    [self.mu, self.__ssX, self.__gamK], \
                    infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                #  NND:p483 + matlab(trainbr.m)
                #
                # 0:   Initialize α, β, and the weights. The weights are initialized
                #      randomly, and then E_d and E_w are computed. Set γ = n, and
                #      compute α and β using (2)(3)↑
                #      ( 'n' is the total number of parameters in the network )
                #
                # I:   |  Take one step of the Levenberg-Marquardt algorithm toward  <---.
                #      |  minimizing the objective function (1)↑                         |
                #      |                                                                 |
                # II:  |  Compute the effective number of parameters (4)↑↓ , making use  |
                #      |  of the Gauss-Newton approximation to the Hessian available in  |
                #      |  the Levenberg-Marquardt training algorithm                     |
                #      |                                                                 |
                # III: |  Compute new estimates for the regularization parameters        |
                #      |  α and β using (2)(3)↑                                          |
                #      |                                                                 |
                # IV:  ↓  Now iterate steps 1 through 3 until convergence  --------------'
                #
                #

                while True:

                    if self.__mu_prc > self.mu_max:
                        stt = TAI.STT_TA_BRK
                        return stt, self.__xsE, self.__testPrf, \
                            self.__validPrf, self.__grad, \
                            [self.__mu_prc, self.__ssX, self.__gamK]
                    # I:
                    A = self.__beta * self.__JJ + self.__I * \
                        (self.__mu_prc + self.__alph)
                    den = self.__beta * self.__Je + self.__alph * self.__X
                    flag_inv = True
                    try:
                        dWb = -(la.solve(A, den, assume_a='pos'))
                    except la.LinAlgError:
                        flag_inv = False

                    if flag_inv and np.all(np.isfinite(dWb)):
                        TA.DRV._updWb(self.__net, dWb)
                        X2 = TA.DRV._clc_Xv(self.__net)
                        ssX2 = float(X2.T@X2)
                        xsE2, self.__testPrf, \
                            self.__validPrf = self.__net.clcPerf()
                        perf2 = self.__beta*xsE2 + self.__alph*ssX2

                        if perf2 < self.__perf:
                            self.__mu_prc = max(
                                self.__mu_prc*self.mu_dec, 1e-20)
                            self.__perf = perf2
                            self.__ssX = ssX2
                            self.__xsE = xsE2
                            self.__X = X2
                            break
                        else:
                            # update is discarded
                            TA.DRV._updWb(self.__net, -dWb)

                    self.__mu_prc = self.__mu_prc*self.mu_inc

                # next step
                J = self.__RTRL.jacob()
                self.__JJ = (J@J.T) / self.__Ne
                self.__e = TA.DRV._clc_e(self.__net, self.__Ne, self.__e)
                self.__Je = -J@self.__e / self.__Ne
                self.__grad = float(2.0 * np.linalg.norm(self.__Je))

                # II:
                if self.__mu_prc <= self.mu_max:
                    # (4)
                    H = self.__beta * self.__JJ + self.__I * self.__alph
                    try:
                        H_inv = la.inv(H)
                    except la.LinAlgError:
                        H_inv = np.linalg.pinv(H)
                    self.__gamK = float(
                        self.__NX - self.__alph * np.trace(H_inv))
                # III:
                if self.__ssX == 0:
                    self.__alph = 1.0
                else:
                    self.__alph = self.__gamK/(2.0*self.__ssX)
                if self.__xsE == 0:
                    self.__beta = 1.0
                else:
                    self.__beta = (self.__Ne-self.__gamK)/(2.0*self.__xsE)
                if self.__beta <= 0:
                    self.__beta = 1.0
                self.__perf = self.__beta*self.__xsE + self.__alph*self.__ssX

                # IV: -> I

                return stt, self.__xsE, self.__testPrf, \
                    self.__validPrf, self.__grad, \
                    [self.__mu_prc, self.__ssX, self.__gamK]

            def taSpecOut(self) -> str:

                mu = f"mu: {self.__mu_prc}" if self.__mu_prc < self.mu_max \
                    else f"mu: {Col.FGYELLOW}{self.__mu_prc}{Col.ENDC}"

                return f"{mu}\n" \
                    f"ssX: {self.__ssX}\n"\
                    f"gamK: {self.__gamK}"

            def sttToStr(self, stt, verb=False):
                if stt == TAI.STT_TA_BRK:
                    return "STT_MU" if not verb else \
                        "[ STT_MU ]: Maximum 'mu' was reached"
                else:
                    return super().sttToStr(stt, verb)

        # BFGS 'Q'uasi-'N'ewton
        class QN(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         goal: float = 1e-4,
                         min_grad: float = 1e-07,
                         max_fail: int | None = None,
                         # line search:
                         searchFcn: str = 'srchbac',
                         scal_tol: int = 20,
                         alpha: float = 0.001,
                         beta: float = 0.1,
                         gama: float = 0.1,
                         delta: float = 0.01,
                         low_lim: float = 0.1,
                         up_lim: float = 0.5,
                         maxstep: float = 100,
                         minstep: float = 1.0e-6):
                """
                Updates weight and bias values using the Broyden-Fletcher-Goldfarb-Shanno
                (BFGS) quasi-Newton method

                [ matlab: 'trainbfg' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                line search:

                `searchFcn` -> Name of line search routine to use \n
                `scal_tol` -> Divide into delta to determine tolerance for linear search \n
                `alpha` -> Scale factor which determines sufficient reduction in perf \n
                `beta` -> Scale factor which determines sufficiently large step size \n
                `gama` -> Parameter to avoid small reductions in performance.
                          Usually set to 0.1\n
                `delta` -> Initial step size in interval location step \n
                `low_lim` -> Lower limit on change in step size \n
                `up_lim` -> Upper limit on change in step size \n
                `maxstep` -> Maximum step length \n
                `minstep` -> Minimum step length \n

                """

                self.epoch = epoch
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.net = None
                self.__bptt = None
                self.__gWb = None
                self.__perf = None
                self.__testPrf = None
                self.__validPrf = None
                self.__grad = None
                self.__I = None
                self.__NX = 0
                self.__Wb = None  # X
                # line search:
                self.searchFcn = searchFcn
                self.__searchFcn = getattr(SFNC, searchFcn)
                self.scal_tol = scal_tol
                self.alpha = alpha
                self.beta = beta
                self.gama = gama
                self.delta = delta
                self.low_lim = low_lim
                self.up_lim = up_lim
                self.maxstep = maxstep
                self.minstep = minstep
                # process
                self.__delta = 0
                self.__tol = 0
                self.__a = 0
                self.__cons_a0 = 0
                self.__perf_old = 0
                self.__ch_perf = 0
                self.__gWb_old = 0
                self.__H = 0
                self.__H_ant = 0
                self.__dWb = 0
                self.__dperf = 0
                self.__dgWb = 0
                self.__Wb_step = 0

            # public:

            def shortName(self):
                return "TA.NO.QN (TA.DRV.BPTT.gWb)"

            def init(self, net: 'DNN'):
                self.net = net
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()
                self.__gWb = -self.__bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gWb))
                self.__delta = self.delta
                self.__tol = self.__delta / self.scal_tol
                self.__a = 0
                self.__cons_a0 = 0
                self.__NX = TA.DRV._getXsz(self.net._layers)
                self.__Wb = TA.DRV._clc_Xv(self.net)
                self.__I = np.identity(self.__NX,
                                       dtype=self.net._get_dtype())
                # initial Search Direction
                self.__updateSearchDirection(0)
                #
                infoStr = f"searchFcn: '{self.searchFcn}'\n"\
                          f"scal_tol: {self.scal_tol}\n"\
                          f"alpha: {self.alpha}\n"\
                          f"beta: {self.beta}\n"\
                          f"gama: {self.gama}\n"\
                          f"delta: {self.delta}\n"\
                          f"low_lim: {self.low_lim}\n"\
                          f"up_lim: {self.up_lim}\n"\
                          f"maxstep: {self.maxstep}\n"\
                          f"minstep: {self.minstep}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, [], [], infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                # minimize the performance along the search direction
                # we use previous delta for next line search
                self.__a, self.__gWb, self.__perf, \
                    retcode, self.__delta, self.__tol = \
                    self.__searchFcn(self.__Wb, self.__dWb, self.__gWb, self.__perf,
                                     self.__dperf, self.__delta, self.__tol,
                                     self.__ch_perf, self)

                self.__Wb_step = self.__a * self.__dWb
                self.__Wb = self.__Wb + self.__Wb_step

                TA.DRV._setWb(self.net, self.__Wb)

                # Gradient and Validation
                if self.__a <= self.__tol:
                    self.__gWb = -self.__bptt.gWb()
                    self.__grad = float(np.linalg.norm(self.__gWb))

                # next step
                self.__perf, self.__testPrf, self.__validPrf = self.net.clcPerf()
                # Next Search Direction
                self.__updateSearchDirection(k)

                if self.__cons_a0 >= 4 or not np.all(np.isfinite(self.__dWb)):
                    stt = TAI.STT_TA_BRK

                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, None

            def sttToStr(self, stt, verb=False):
                if stt == TAI.STT_TA_BRK:
                    if not np.all(np.isfinite(self.__dWb)):
                        return "STT_INV_ERR" if not verb else \
                            "[ STT_INV_ERR ]: Precision problems in matrix inversions"
                    return "STT_MIN_STEP" if not verb else \
                        "[ STT_MIN_STEP ]: Line search produced no minimum (cons_a0 >= 4)"
                else:
                    return super().sttToStr(stt, verb)

            def get_gWb(self):
                return self.__bptt.gWb()

            def setWb(self, X):
                TA.DRV._setWb(self.net, X)

            # private:

            def __updateSearchDirection(self, k):

                if self.__a <= self.__tol:
                    # first and reset search iteration
                    self.__perf_old = self.__perf
                    self.__ch_perf = self.__perf
                    # initial gradient and norm of gradient
                    self.__gWb_old = self.__gWb.copy()
                    # initial search direction and initial slope
                    self.__H = self.__I.copy()
                    self.__dWb = -self.__gWb
                    self.__dperf = self.__gWb.T@self.__dWb
                else:
                    # after first search iteration
                    # calculate change in gradient
                    self.__dgWb = self.__gWb - self.__gWb_old
                    # calculate change in performance and save old performance
                    self.__ch_perf = self.__perf - self.__perf_old
                    self.__perf_old = self.__perf
                    # calculate new Hessian approximation
                    # If H is rank deficient, use previous H matrix.
                    self.__H_ant = self.__H.copy()
                    den1 = self.__gWb_old.T@self.__dWb
                    den2 = self.__dgWb.T@self.__Wb_step
                    if den1[0, 0] != 0:
                        self.__H = self.__H + \
                            (self.__gWb_old@self.__gWb_old.T) / den1
                    if den2[0, 0] != 0:
                        self.__H = self.__H + \
                            (self.__dgWb@self.__dgWb.T) / den2
                    if np.isnan(self.__H).any() or \
                            (np.linalg.matrix_rank(self.__H) != self.__NX):
                        self.__H = self.__H_ant
                    # calculate new search direction
                    try:
                        self.__dWb = np.linalg.solve(self.__H, -self.__gWb)
                    except np.linalg.LinAlgError:
                        self.__dWb = np.full_like(self.__gWb, np.nan)
                    # check for a descent direction
                    self.__dperf = self.__gWb.T@self.__dWb
                    if self.__dperf > 0:
                        self.__H = self.__I.copy()
                        self.__dWb = -self.__gWb
                        self.__dperf = self.__gWb.T@self.__dWb
                    # save old norm of gradient
                    self.__grad = float(np.sqrt(self.__gWb.T@self.__gWb))
                    self.__gWb_old = self.__gWb

                self.__cons_a0 = (self.__cons_a0 + 1) * \
                    ((k > 1) and (self.__a == 0))

    # 'C'onjugate 'G'radient 'M'ethods
    class CGM:
        """
        'C'onjugate 'G'radient 'M'ethods
        """

        # 'S'caled 'C'onjugate 'G'radient
        class SCG(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         sigma: float = 5.0e-5,  # σ
                         lamb: float = 5.0e-7,   # λ
                         goal: float = 0,
                         min_grad: float = 1e-6,
                         max_fail: int | None = None):
                """
                'S'caled 'C'onjugate 'G'radient \n
                A network training function that updates weight and bias values
                according to the scaled conjugate gradient method

                [ matlab: 'trainscg' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                           data set before cutting off execution. \n

                `sigma`(σ) -> Determines change in weight for second derivative
                              approximation \n

                `lamb`(λ) -> Parameter for regulating the indefiniteness
                             of the Hessian \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                """
                self.epoch = epoch
                self.sigma = sigma
                self.lamb = lamb
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.__net = None
                self.__bptt = None
                self.__gWb = None
                self.__perf = None
                self.__tperf = None
                self.__vperf = None
                self.__grad = None
                self.__success = True
                self.__lambdab = 0
                self.__lambdak = lamb
                self.__deltak = None
                self.__dWb = None
                self.__nrmsqr_dWb = None
                self.__norm_dWb = 0
                self.__Wb = None
                self.__lengthWB = 0

            # public:

            def shortName(self):
                return "TA.CGM.SCG (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.__net = net
                stt = TAI.STT_INI
                self.__bptt = TA.DRV.BPTT(net)
                self.__success = True
                self.__lambdab = 0.0
                self.__lambdak = self.lamb
                self.__perf, self.__tperf, \
                    self.__vperf = self.__net.clcPerf()
                self.__gWb = self.__bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gWb))
                self.__Wb = TA.DRV._clc_Xv(net)
                self.__lengthWB = self.__Wb.shape[0]
                # Initial search direction and norm
                self.__dWb = self.__gWb.copy()
                self.__nrmsqr_dWb = float(self.__dWb.T @ self.__dWb)
                self.__norm_dWb = float(np.sqrt(self.__nrmsqr_dWb))
                #
                infoStr = f"sigma: {self.sigma}\n"\
                          f"lamb: {self.lamb}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__perf, self.__tperf, \
                    self.__vperf, self.__grad, None, None, infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                try:
                    # if success is true, calculate second order information
                    if self.__success:
                        sigmak = self.sigma / self.__norm_dWb
                        Wb_temp = self.__Wb + sigmak * self.__dWb
                        TA.DRV._setWb(self.__net, Wb_temp)
                        gWb_temp = self.__bptt.gWb()
                        sk = (self.__gWb - gWb_temp)/sigmak
                        self.__deltak = float(self.__dWb.T @ sk)

                    self.__deltak = self.__deltak + (self.__lambdak - self.__lambdab) \
                        * self.__nrmsqr_dWb

                    # iF deltak <= 0 then make the Hessian matrix positive definite
                    if self.__deltak <= 0:
                        lambdab = 2.0*(self.__lambdak -
                                       self.__deltak / self.__nrmsqr_dWb)
                        self.__deltak = -self.__deltak + self.__lambdak * self.__nrmsqr_dWb
                        self.__lambdak = lambdab

                    # calculate step
                    muk = float(self.__dWb.T @ self.__gWb)
                    alphak = muk / self.__deltak

                    # calculate the comparison parameter
                    Wb_temp = self.__Wb + alphak * self.__dWb

                    TA.DRV._setWb(self.__net, Wb_temp)
                    perf_temp, tperf2, vperf2 = self.__net.clcPerf()
                    gWb_temp = self.__bptt.gWb()

                    difk = 2.0 * self.__deltak * \
                        (self.__perf - perf_temp)/(muk**2)

                    # if difk >= 0 then a successful reduction in error can be made
                    if difk >= 0:
                        gX_old = self.__gWb
                        self.__Wb = Wb_temp
                        self.__perf = perf_temp
                        self.__tperf = tperf2
                        self.__vperf = vperf2
                        self.__gWb = gWb_temp
                        self.__grad = float(np.linalg.norm(self.__gWb))
                        self.__lambdab = 0.0
                        self.__success = True

                        # restart the algorithm the first and every lengthWB iterations
                        if k % self.__lengthWB == 1:
                            self.__dWb = self.__gWb.copy()
                        else:
                            betak = float(self.__gWb.T @ self.__gWb -
                                          self.__gWb.T @ gX_old) / muk
                            self.__dWb = self.__gWb + betak * self.__dWb

                        self.__nrmsqr_dWb = float(self.__dWb.T @ self.__dWb)
                        self.__norm_dWb = float(np.sqrt(self.__nrmsqr_dWb))

                        # if difk >= 0.75, then reduce the scale parameter
                        if difk >= 0.75:
                            self.__lambdak = 0.25 * self.__lambdak
                    else:
                        TA.DRV._setWb(self.__net, self.__Wb)
                        self.__lambdab = self.__lambdak
                        self.__success = False

                    # if difk < 0.25, then increase the scale parameter
                    if (difk < 0.25) and self.__nrmsqr_dWb != 0:
                        self.__lambdak = self.__lambdak +\
                            self.__deltak*(1 - difk)/self.__nrmsqr_dWb

                except Exception:
                    TA.DRV._setWb(self.__net, self.__Wb)
                    self.__lambdab = self.__lambdak
                    self.__success = False

                return stt, self.__perf, self.__tperf, \
                    self.__vperf, self.__grad, None

        # 'P'owell-'B'eale 'R'estarts
        class PBR(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         goal: float = 0,
                         min_grad: float = 1e-10,
                         max_fail: int | None = None,
                         # line search:
                         searchFcn: str = 'srchcha',
                         scal_tol: int = 20,
                         alpha: float = 0.001,
                         beta: float = 0.1,
                         gama: float = 0.1,
                         delta: float = 0.01,
                         low_lim: float = 0.1,
                         up_lim: float = 0.5,
                         maxstep: int = 100,
                         minstep: float = 1.0e-6,
                         bmax: float = 26):
                """
                'P'owell-'B'eale 'R'estarts is a network training function that
                updates weight and bias values according to the conjugate gradient
                backpropagation with Powell-Beale restarts

                [ matlab: 'traincgb' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                line search:

                `searchFcn`-> Name of line search routine to use. \n
                `scal_tol` -> Divide into `delta` to determine tolerance for linear search. \n
                `alpha` -> Scale factor which determines sufficient reduction in perf. \n
                `beta`  -> Scale factor which determines sufficiently large step size. \n
                `gama`  -> Parameter to avoid small reductions in performance. Usually set
                            to 0.1. (See use in SRCHCHA.) \n
                `delta` -> Initial step size in interval location step. \n
                `low_lim` -> Lower limit on change in step size. \n
                `up_lim`  -> Upper limit on change in step size. \n
                `maxstep` -> Maximum step length. \n
                `minstep` -> Minimum step length. \n
                `bmax`    -> Maximum step size. \n

                """
                self.epoch = epoch
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.net = None
                self.bptt = None
                self.__perf = None
                self.__testPrf = None
                self.__validPrf = None
                self.__gX = None
                self.__grad = None
                self.__NX = 0
                self.__Wb = None  # X
                # line search:
                self.searchFcn = searchFcn
                self.__searchFcn = getattr(SFNC, searchFcn)
                self.scal_tol = scal_tol
                self.alpha = alpha
                self.beta = beta
                self.gama = gama
                self.delta = delta
                self.low_lim = low_lim
                self.up_lim = up_lim
                self.maxstep = maxstep
                self.minstep = minstep
                self.bmax = bmax
                # process
                self.__delta = 0
                self.__tol = 0
                self.__a = 0
                self.__perf_old = 0
                self.__ch_perf = 0
                self.__norm_sqr = 0
                self.__dX_old = 0
                self.__gX_old = 0
                self.__dgX_t = 0
                self.__dX_t = 0
                self.__dX_gXt = 0
                self.__dX = 0
                self.__t = 0
                self.__Z1 = 0
                self.__Z2 = 0
                self.__dperf = 0

            # public:

            def shortName(self):
                return "TA.CGM.PBR (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.net = net
                stt = TAI.STT_INI
                self.bptt = TA.DRV.BPTT(net)
                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()
                self.__gX = -self.bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gX))
                self.__NX = TA.DRV._getXsz(self.net._layers)
                self.__Wb = TA.DRV._clc_Xv(self.net)
                self.__delta = self.delta
                self.__tol = self.__delta / self.scal_tol
                self.__a = 1.0
                # Initial Search Direction
                self.__initialSearchDirection()
                #
                infoStr = f"searchFcn: '{self.searchFcn}'\n"\
                          f"scal_tol: {self.scal_tol}\n"\
                          f"alpha: {self.alpha}\n"\
                          f"beta: {self.beta}\n"\
                          f"gama: {self.gama}\n"\
                          f"delta: {self.delta}\n"\
                          f"low_lim: {self.low_lim}\n"\
                          f"up_lim: {self.up_lim}\n"\
                          f"maxstep: {self.maxstep}\n"\
                          f"minstep: {self.minstep}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, ['a'], [self.__a], infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                # minimize the performance along the search direction
                self.__a, self.__gX, self.__perf, retcode, self.__delta, self.__tol =\
                    self.__searchFcn(self.__Wb, self.__dX, self.__gX, self.__perf,
                                     self.__dperf, self.__delta, self.__tol,
                                     self.__ch_perf, self)
                self.__a = float(self.__a)
                self.__Wb = self.__Wb + self.__a * self.__dX
                TA.DRV._setWb(self.net, self.__Wb)

                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()

                # Next Search Direction
                self.__updateSearchDirection(k)

                # STOP
                if self.__a == 0:
                    stt = TAI.STT_TA_BRK

                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, [self.__a]

            def get_gWb(self):
                return self.bptt.gWb()

            def setWb(self, X):
                TA.DRV._setWb(self.net, X)

            def taSpecOut(self) -> str:

                a = f"a: {self.__a}" if self.__a >= self.minstep  \
                    else f"a: {Col.FGYELLOW}{self.__a}{Col.ENDC}"
                return f"{a}"

            def sttToStr(self, stt, verb=False):

                if stt == TAI.STT_TA_BRK:
                    return "STT_MIN_STEP" if not verb else \
                        "[ STT_MIN_STEP ]: Minimum step 'minstep' was reached"
                else:
                    return super().sttToStr(stt, verb)

            # private:

            def __initialSearchDirection(self):

                # performance
                self.__perf_old = self.__perf
                self.__ch_perf = self.__perf

                # initial gradient and norm of gradient
                self.__norm_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(self.__norm_sqr))
                self.__dX_old = -self.__gX
                self.__gX_old = self.__gX.copy()
                self.__dgX_t = np.zeros((self.__NX, 1),
                                        dtype=self.net._get_dtype())
                self.__dX_t = self.__dgX_t
                self.__dX_gXt = 1.0

                # initial search direction and initial slope
                if self.__grad == 0:
                    self.__dX = -self.__gX
                else:
                    self.__dX = -self.__gX / self.__grad

                self.__dperf = float(self.__gX.T @ self.__dX)

                # initialize restart location
                self.__t = 1

            def __updateSearchDirection(self, k):

                # calculate change in performance and norm of gradient
                normnew_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(normnew_sqr))
                self.__ch_perf = self.__perf - self.__perf_old

                # check for restart
                if (np.abs(float(self.__gX_old.T @ self.__gX)) >= 0.2*normnew_sqr) or \
                   ((k-self.__t) >= self.__NX):
                    self.__t = k - 1
                    self.__dgX_t = self.__gX - self.__gX_old
                    self.__dX_t = self.__dX_old.copy()
                    self.__dX_gXt = float(self.__dX_t.T @ self.__dgX_t)

                # calculate search direction modification parameters
                if (k == self.__t + 1):
                    self.__Z2 = 0.0
                elif (self.__dX_gXt == 0):
                    self.__Z2 = 0.0
                else:
                    self.__Z2 = float(
                        self.__gX.T @ self.__dgX_t) / self.__dX_gXt

                dgX = self.__gX - self.__gX_old
                denom = float(self.__dX_old.T @ dgX)
                if (denom == 0):
                    self.__Z1 = 0.0
                else:
                    self.__Z1 = float(self.__gX.T @ dgX) / denom

                # calculate new search direction
                self.__dX = -self.__gX + self.__dX_old * self.__Z1 + \
                    self.__dX_t * self.__Z2

                # save new directions and norm of gradient
                self.__dX_old = self.__dX.copy()
                self.__gX_old = self.__gX.copy()
                self.__perf_old = self.__perf

                # normalize search direction
                norm_dX = float(np.linalg.norm(self.__dX))
                if norm_dX != 0:
                    self.__dX = self.__dX / norm_dX

                # check for a descent direction
                self.__dperf = float(self.__gX.T @ self.__dX)
                if (self.__dperf >= -0.001 * self.__grad):
                    if (self.__grad == 0):
                        self.__dX = -self.__gX
                    else:
                        self.__dX = -self.__gX / self.__grad
                    self.__dX_old = -self.__gX
                    self.__t = k
                    self.__dgX_t = np.zeros((self.__NX, 1),
                                            dtype=self.net._get_dtype())
                    self.__dX_t = self.__dgX_t
                    self.__dX_gXt = 1.0
                    self.__dperf = float(self.__gX.T @ self.__dX)

        # 'F'letcher-'R'eeves 'U'pdates
        class FRU(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         goal: float = 0,
                         min_grad: float = 1e-10,
                         max_fail: int | None = None,
                         # line search:
                         searchFcn: str = 'srchcha',
                         scal_tol: int = 20,
                         alpha: float = 0.001,
                         beta: float = 0.1,
                         gama: float = 0.1,
                         delta: float = 0.01,
                         low_lim: float = 0.1,
                         up_lim: float = 0.5,
                         maxstep: int = 100,
                         minstep: float = 1.0e-6,
                         bmax: float = 26):
                """
                A network training function that updates weight and bias values
                according to the conjugate gradient backpropagation with
                'F'letcher-'R'eeves 'U'pdates.

                [ matlab: 'traincgf' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                line search:

                `searchFcn`-> Name of line search routine to use. \n
                `scal_tol` -> Divide into `delta` to determine tolerance for linear search. \n
                `alpha` -> Scale factor which determines sufficient reduction in perf. \n
                `beta`  -> Scale factor which determines sufficiently large step size. \n
                `gama`  -> Parameter to avoid small reductions in performance. Usually set
                            to 0.1. (See use in SRCHCHA.) \n
                `delta` -> Initial step size in interval location step. \n
                `low_lim` -> Lower limit on change in step size. \n
                `up_lim`  -> Upper limit on change in step size. \n
                `maxstep` -> Maximum step length. \n
                `minstep` -> Minimum step length. \n
                `bmax`    -> Maximum step size. \n

                """

                self.epoch = epoch
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.net = None
                self.bptt = None
                self.__perf = None
                self.__testPrf = None
                self.__validPrf = None
                self.__gX = None
                self.__grad = None
                self.__NX = 0
                self.__Wb = None  # X
                # line search:
                self.searchFcn = searchFcn
                self.__searchFcn = getattr(SFNC, searchFcn)
                self.scal_tol = scal_tol
                self.alpha = alpha
                self.beta = beta
                self.gama = gama
                self.delta = delta
                self.low_lim = low_lim
                self.up_lim = up_lim
                self.maxstep = maxstep
                self.minstep = minstep
                self.bmax = bmax
                # process
                self.__delta = 0
                self.__tol = 0
                self.__a = 0
                self.__perf_old = 0
                self.__ch_perf = 0
                self.__norm_sqr = 0
                self.__dX = 0
                self.__dX_old = 0
                self.__dperf = 0
                self.__Z = 0

            # public:

            def shortName(self):
                return "TA.CGM.FRU (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.net = net
                stt = TAI.STT_INI
                self.bptt = TA.DRV.BPTT(net)
                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()
                self.__gX = -self.bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gX))
                self.__NX = TA.DRV._getXsz(self.net._layers)
                self.__Wb = TA.DRV._clc_Xv(self.net)
                self.__delta = self.delta
                self.__tol = self.__delta / self.scal_tol
                self.__a = 1.0
                # Initial Search Direction
                self.__initialSearchDirection()
                #
                infoStr = f"searchFcn: '{self.searchFcn}'\n"\
                          f"scal_tol: {self.scal_tol}\n"\
                          f"alpha: {self.alpha}\n"\
                          f"beta: {self.beta}\n"\
                          f"gama: {self.gama}\n"\
                          f"delta: {self.delta}\n"\
                          f"low_lim: {self.low_lim}\n"\
                          f"up_lim: {self.up_lim}\n"\
                          f"maxstep: {self.maxstep}\n"\
                          f"minstep: {self.minstep}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, ['a'], [self.__a], infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                # minimize the performance along the search direction    k=2
                self.__a, self.__gX, self.__perf, retcode, self.__delta, self.__tol =\
                    self.__searchFcn(self.__Wb, self.__dX, self.__gX, self.__perf,
                                     self.__dperf, self.__delta, self.__tol,
                                     self.__ch_perf, self)
                self.__a = float(self.__a)
                self.__Wb = self.__Wb + self.__a * self.__dX
                TA.DRV._setWb(self.net, self.__Wb)

                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()

                # Next Search Direction
                self.__updateSearchDirection(k)

                # STOP
                if self.__a == 0:
                    stt = TAI.STT_TA_BRK

                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, [self.__a]

            def get_gWb(self):
                return self.bptt.gWb()

            def setWb(self, X):
                TA.DRV._setWb(self.net, X)

            def taSpecOut(self) -> str:

                a = f"a: {self.__a}" if self.__a >= self.minstep  \
                    else f"a: {Col.FGYELLOW}{self.__a}{Col.ENDC}"
                return f"{a}"

            def sttToStr(self, stt, verb=False):

                if stt == TAI.STT_TA_BRK:
                    return "STT_MIN_STEP" if not verb else \
                        "[ STT_MIN_STEP ]: Minimum step 'minstep' was reached"
                else:
                    return super().sttToStr(stt, verb)

            # private:

            def __initialSearchDirection(self):

                # performance
                self.__perf_old = self.__perf
                self.__ch_perf = self.__perf

                # initial gradient and norm of gradient
                self.__norm_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(self.__norm_sqr))
                self.__dX_old = -self.__gX.copy()

                # initial search direction and initial slope
                if self.__grad == 0:
                    self.__dX = -self.__gX
                else:
                    self.__dX = -self.__gX / self.__grad

                self.__dperf = float(self.__gX.T @ self.__dX)

            def __updateSearchDirection(self, k):

                # calculate change in performance and norm of gradient
                normnew_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(normnew_sqr))
                self.__ch_perf = self.__perf - self.__perf_old

                # calculate search direction modification parameter
                if k % self.__NX == 0 or self.__norm_sqr == 0:
                    self.__Z = 0.0
                else:
                    self.__Z = normnew_sqr / self.__norm_sqr

                # calculate new search direction
                self.__dX = -self.__gX + self.__dX_old * self.__Z

                # save new directions and norm of gradient
                self.__dX_old = self.__dX
                self.__norm_sqr = normnew_sqr
                self.__perf_old = self.__perf

                # normalize search direction
                norm_dX = float(np.linalg.norm(self.__dX))
                if norm_dX != 0:
                    self.__dX = self.__dX / norm_dX

                # check for a descent direction
                self.__dperf = float(self.__gX.T @ self.__dX)
                if (self.__dperf >= 0):
                    if (self.__grad == 0):
                        self.__dX = -self.__gX
                    else:
                        self.__dX = -self.__gX / self.__grad
                    self.__dX_old = -self.__gX
                    self.__dperf = float(self.__gX.T @ self.__dX)

        # 'P'olak-'R'ibiére 'U'pdates
        class PRU(TAI):

            def __init__(self,
                         epoch: int = 1000,
                         goal: float = 0,
                         min_grad: float = 1e-10,
                         max_fail: int | None = None,
                         # line search:
                         searchFcn: str = 'srchcha',
                         scal_tol: int = 20,
                         alpha: float = 0.001,
                         beta: float = 0.1,
                         gama: float = 0.1,
                         delta: float = 0.01,
                         low_lim: float = 0.1,
                         up_lim: float = 0.5,
                         maxstep: int = 100,
                         minstep: float = 1.0e-6,
                         bmax: float = 26):
                """
                A network training function that updates weight and bias values
                according to the conjugate gradient backpropagation with
                'P'olak-'R'ibiere 'U'pdates.

                [ matlab: 'traincgp' ]

                ---
                `epoch` -> The maximum allowed loops over the entire training
                  data set before cutting off execution. \n

                `goal` -> The performance goal (e.g., Mean Squared Error target). Training
                  stops immediately if the network's performance drops below this value. \n

                `min_grad` -> The minimum performance gradient magnitude. Training halts if
                  the gradient magnitude drops below this threshold. \n

                `max_fail` -> Maximum validation checks that can sequentially fail
                  (error increasing instead of decreasing) before the system automatically
                   stops training early to prevent overfitting. \n
                   note: works only if dataDivRat (see: DNN) is defined with a validation set.

                line search:

                `searchFcn`-> Name of line search routine to use. \n
                `scal_tol` -> Divide into `delta` to determine tolerance for linear search. \n
                `alpha` -> Scale factor which determines sufficient reduction in perf. \n
                `beta`  -> Scale factor which determines sufficiently large step size. \n
                `gama`  -> Parameter to avoid small reductions in performance. Usually set
                            to 0.1. (See use in SRCHCHA.) \n
                `delta` -> Initial step size in interval location step. \n
                `low_lim` -> Lower limit on change in step size. \n
                `up_lim`  -> Upper limit on change in step size. \n
                `maxstep` -> Maximum step length. \n
                `minstep` -> Minimum step length. \n
                `bmax`    -> Maximum step size. \n

                """

                self.epoch = epoch
                self.goal = goal
                self.min_grad = min_grad
                self.max_fail = max_fail
                self.net = None
                self.bptt = None
                self.__perf = None
                self.__testPrf = None
                self.__validPrf = None
                self.__gX = None
                self.__grad = None
                self.__NX = 0
                self.__Wb = None  # X
                # line search:
                self.searchFcn = searchFcn
                self.__searchFcn = getattr(SFNC, searchFcn)
                self.scal_tol = scal_tol
                self.alpha = alpha
                self.beta = beta
                self.gama = gama
                self.delta = delta
                self.low_lim = low_lim
                self.up_lim = up_lim
                self.maxstep = maxstep
                self.minstep = minstep
                self.bmax = bmax
                # process
                self.__delta = 0
                self.__tol = 0
                self.__a = 0
                self.__perf_old = 0
                self.__ch_perf = 0
                self.__norm_sqr = 0
                self.__dX = 0
                self.__dX_old = 0
                self.__gX_old = 0
                self.__dperf = 0
                self.__Z = 0

            # public:

            def shortName(self):
                return "TA.CGM.PRU (TA.DRV.BPTT)"

            def init(self, net: 'DNN'):
                self.net = net
                stt = TAI.STT_INI
                self.bptt = TA.DRV.BPTT(net)
                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()
                self.__gX = -self.bptt.gWb()
                self.__grad = float(np.linalg.norm(self.__gX))
                self.__NX = TA.DRV._getXsz(self.net._layers)
                self.__Wb = TA.DRV._clc_Xv(self.net)
                self.__delta = self.delta
                self.__tol = self.__delta / self.scal_tol
                self.__a = 1.0
                # Initial Search Direction
                self.__initialSearchDirection()
                #
                infoStr = f"searchFcn: '{self.searchFcn}'\n"\
                          f"scal_tol: {self.scal_tol}\n"\
                          f"alpha: {self.alpha}\n"\
                          f"beta: {self.beta}\n"\
                          f"gama: {self.gama}\n"\
                          f"delta: {self.delta}\n"\
                          f"low_lim: {self.low_lim}\n"\
                          f"up_lim: {self.up_lim}\n"\
                          f"maxstep: {self.maxstep}\n"\
                          f"minstep: {self.minstep}\n"\
                          f"goal: {self.goal}\n"\
                          f"min_grad: {self.min_grad}\n"\
                          f"max_fail: {self.max_fail}\n"
                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, [
                        'a'], [self.__a], infoStr

            def next(self, k: int):

                stt = TAI.STT_PRC

                # minimize the performance along the search direction    k=2
                self.__a, self.__gX, self.__perf, retcode, self.__delta, self.__tol =\
                    self.__searchFcn(self.__Wb, self.__dX, self.__gX, self.__perf,
                                     self.__dperf, self.__delta, self.__tol,
                                     self.__ch_perf, self)
                self.__a = float(self.__a)
                self.__Wb = self.__Wb + self.__a * self.__dX
                TA.DRV._setWb(self.net, self.__Wb)

                self.__perf, self.__testPrf, \
                    self.__validPrf = self.net.clcPerf()

                # Next Search Direction
                self.__updateSearchDirection(k)

                # STOP
                if self.__a == 0:
                    stt = TAI.STT_TA_BRK

                return stt, self.__perf, self.__testPrf, \
                    self.__validPrf, self.__grad, [self.__a]

            def get_gWb(self):
                return self.bptt.gWb()

            def setWb(self, X):
                TA.DRV._setWb(self.net, X)

            def taSpecOut(self) -> str:

                a = f"a: {self.__a}" if self.__a >= self.minstep  \
                    else f"a: {Col.FGYELLOW}{self.__a}{Col.ENDC}"
                return f"{a}"

            def sttToStr(self, stt, verb=False):

                if stt == TAI.STT_TA_BRK:
                    return "STT_MIN_STEP" if not verb else \
                        "[ STT_MIN_STEP ]: Minimum step 'minstep' was reached"
                else:
                    return super().sttToStr(stt, verb)

            # private:

            def __initialSearchDirection(self):

                # performance
                self.__perf_old = self.__perf
                self.__ch_perf = self.__perf

                # initial gradient and norm of gradient
                self.__norm_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(self.__norm_sqr))
                self.__dX_old = -self.__gX.copy()
                self.__gX_old = self.__gX.copy()

                # Initial search direction and initial slope
                if self.__grad == 0:
                    self.__dX = -self.__gX
                else:
                    self.__dX = -self.__gX / self.__grad

                self.__dperf = float(self.__gX.T @ self.__dX)

            def __updateSearchDirection(self, k):

                # Calculate change in performance and norm of gradient
                normnew_sqr = float(self.__gX.T @ self.__gX)
                self.__grad = float(np.sqrt(normnew_sqr))
                self.__ch_perf = self.__perf - self.__perf_old

                # calculate search direction modification parameter
                if k % self.__NX == 0 or self.__norm_sqr == 0:
                    self.__Z = 0.0
                else:
                    self.__Z = float((self.__gX-self.__gX_old).T @
                                     self.__gX) / self.__norm_sqr

                # Calculate new search direction
                self.__dX = -self.__gX + self.__dX_old * self.__Z

                # Save new directions and norm of gradient
                self.__gX_old = self.__gX.copy()
                self.__dX_old = self.__dX.copy()
                self.__norm_sqr = normnew_sqr
                self.__perf_old = self.__perf

                # normalize search direction
                norm_dX = float(np.linalg.norm(self.__dX))
                if norm_dX != 0:
                    self.__dX = self.__dX / norm_dX

                # check for a descent direction
                self.__dperf = float(self.__gX.T @ self.__dX)
                if (self.__dperf >= -0.001*self.__grad):
                    if (self.__grad == 0):
                        self.__dX = -self.__gX
                    else:
                        self.__dX = -self.__gX / self.__grad
                    self.__dX_old = -self.__gX.copy()
                    self.__dperf = float(self.__gX.T @ self.__dX)

    def _raiseException(msg: str):
        msg = f"{Col.FGRED}{msg}{Col.ENDC}"
        raise DNNTAError(msg)
