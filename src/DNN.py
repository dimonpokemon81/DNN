# ##################################################################### #
#                                                                       #
#  DNN - 'D'ynamic 'N'eural 'N'etwork                                   #
#                                                                       #
#  [ started: 1/8/2026 ]                                                #
#                                                                       #
#  @author: Pisekov Dmitriy                                             #
#           dimonpokemon81 (github)                                     #
#           pisekovdmitriy@gmail.com                                    #
#                                                                       #
#  [ last retest: 12/15/2026 ]                                          #
#                                                                       #
# ##################################################################### #

import numpy as np
from numpy import ndarray as ndarray  # (pip or pip3) install numpy
from DNN_G import *
from DNN_TA import *
from DNN_F import *
import io
from datetime import datetime
import random


class DNNError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class DNN:  # 'D'ynamic 'N'eural 'N'etwork

    M_DTYPE = np.float64  # all Matrix data-type

    class IN:   # 'IN'put

        _type_id = 'IN'

        def __init__(self,
                     id: str,
                     inp: list | ndarray = None
                     ):
            """
            `'IN'put`

            `id` -> sane id for clarity and connections resolving \n
            `inp` -> [ ['inp'ut, .. `R`], [ ... ], ... `Q` ] \n
            Note: `inp-R` can differ from other `IN-inp-R`,
             but `Q`(s) must be equal
            """

            self._base: DNN = None
            self._id = id
            self._inp = [] if inp is None else inp
            self._Q = 0
            self._R = 0
            self._idx = 0

            # sim
            self._extSimInp = None

            self.__itsToNp()

        # --- init

        def _init(self, base, idx=None):

            self._base = base
            if idx is not None:
                self._idx = idx

            # checking the uniqueness of 'id':
            for inp in base._inputs:
                if inp != self and inp._id == self._id:
                    DNN._raiseException(f"[ DNN.IN '{self._id}' ]: not unique 'id' "
                                        "[ hint: check for 'DNN.IN' duplicate ]")

            if self._base._Q is None:
                self._base._Q = self._Q
            elif self._base._Q != self._Q:
                DNN._raiseException(f"[ DNN.IN '{self._id}' ]: inconsistent 'Q' "
                                    "[ hint: check all 'IN' samples size "
                                    "(also check DNN.updIN 'inps' samples size) ]")

        def __itsToNp(self):

            if isinstance(self._inp, ndarray):
                if self._inp.ndim == 0:
                    DNN._raiseException(f"[ DNN.IN '{self._id}' ]: 0D scalar "
                                        "array is not supported")

            if self._inp is not None and len(self._inp) > 0:
                self._inp = DNN._to_3d_array(self._inp, f"DNN.IN '{self._id}'")
                self._Q = self._inp.shape[0]
                self._R = self._inp.shape[1]
            else:
                self._inp = []
                self._Q = 0
                self._R = 0

        # --- update

        def _updIN(self, base, inp):

            self._inp = inp
            self.__itsToNp()
            self._init(base)

        # --- prc/hlp

        def _reset(self, prc):

            self._extSimInp = None
            # ...

        def _print(self, i, prefix=""):

            print(
                f"\n{prefix}[ IN:{i+1} id:'{self._id}' R:{self._R} Q:{self._Q} ]")
            print()
            if self._Q > 0:
                npToStr(self._inp, head="[ inp ]: ", round=4,
                        printOut=True)
            else:
                print("[ inp ]: [] (not set)")

    class LW:   # 'L'ayer 'W'eight

        _type_id = 'LW'

        def __init__(self, id: str, delay: int | list = 0,
                     W: float | int | ndarray | list | None = None):
            """
            `'L'ayer 'W'eight` \n

            `id`    -> sane `id` for clarity and connections resolving \n
            `delay` -> connection delay \n
             `<int>`  ->  0  -> no delay, n(any>0) means [1,2,3,n] \n
             `<list>` -> [0] or [] -> no delay, else: [n] or [1,2,3] or [4,5,6]
                         or [2,5,9,n] ... (note: ascending order, n>0) \n
              !!! Crucial note: in MATLAB, delay 'n' here corresponds to [n] \n
                ('1' works the same in both)

            `W` -> weights: <floatXXX> [ outN x ( delN * inN ) ] (*) \n
             `<float | int>`  -> all the same (=`W`) \n
             `<ndarray>` -> must match the `W`-structure(*) \n
             `<list>`    -> must match the `W`-structure(*) \n
             `<None>`    -> set random (default)
            """

            self._id = id
            self._cnnRef: 'DNN.IN | DNN.LAY | None' = None
            self._delay = delay
            self._W = W
            self._D = None
            self._Wp = None
            self._isIW = False

            self._inN = 0
            self._outN = 0
            self._delN = 0
            self._inDN = 0
            self._hasDel = False
            self.__initDel()

        # --- init

        def _init(self, ref, neuronN):

            self._cnnRef = ref

            if isinstance(ref, DNN.IN):
                self._isIW = True
                self._inN = ref._R
                self._outN = neuronN
            elif isinstance(ref, DNN.LAY):
                self._inN = ref._neuronN
                self._outN = neuronN

            self.__initWD()

        def __initDel(self):

            def badArg():
                DNN._raiseException(f"[ DNN.LW '{self._id}' ]: bad 'delay' argument "
                                    "[ hint: see header ]")

            if isinstance(self._delay, int):

                if self._delay > 0:
                    self._delay = list(range(1, self._delay+1))
                    self._hasDel = True
                    self._delN = len(self._delay)
                elif self._delay == 0:
                    self._delay = [0]
                    self._delN = 1  # [ yes, 1 ]
                    self._hasDel = False
                else:
                    badArg()

            elif isinstance(self._delay, list):

                dl = len(self._delay)

                if dl == 0 or (dl == 1 and self._delay[0] == 0):
                    self._delay = [0]
                    self._delN = 1  # [ yes, 1 ]
                    self._hasDel = False
                else:
                    isSorted = all(self._delay[i] <= self._delay[i+1]
                                   for i in range(len(self._delay) - 1))
                    if not isSorted:
                        badArg()
                    self._hasDel = True
                    self._delN = len(self._delay)
            else:
                badArg()

        def __initWD(self):

            #
            #  W: ( _outN x ( _delN * _inN ) )
            #  D: ( ( _delN * _inN )  x  1   )
            #

            self._inDN = self._delN*self._inN

            def check():
                if self._W.dtype != DNN.M_DTYPE:
                    DNN._raiseException(
                        f"[ DNN.LW '{self._id}' ]: the extern 'W' has bad data-type"
                        " [ hint: check: DNN.M_DTYPE ]")
                if self._W.ndim != 2 or \
                    self._W.shape[0] != self._outN or \
                        self._W.shape[1] != self._inDN:
                    DNN._raiseException(
                        f"[ DNN.LW '{self._id}' ]: the extern 'W' has "
                        "bad structure [ hint: check: ( outN x ( delN * inN ) ) ]")
            if self._inDN > 0:
                # 'W'eight matrix
                if (isinstance(self._W, (float, int)) and not
                        isinstance(self._W, bool)):
                    v = self._W
                    self._W = np.zeros((self._outN, self._inDN),
                                       dtype=DNN.M_DTYPE)
                    self._W.fill(v)
                elif isinstance(self._W, ndarray):
                    check()
                elif isinstance(self._W, list):
                    try:
                        self._W = np.array(self._W, dtype=DNN.M_DTYPE)
                    except Exception:
                        DNN._raiseException(
                            f"[ DNN.LW '{self._id}' ]: the extern 'W' "
                            "list has invalid elements or shape"
                            " [ hint: check: ( outN x ( delN * inN ) ) ]")
                    check()
                elif self._W is None:
                    self._W = np.zeros((self._outN, self._inDN),
                                       dtype=DNN.M_DTYPE)
                    fillRand(self._W)
                else:
                    DNN._raiseException(f"[ DNN.LW '{self._id}' ]: the extern 'W' "
                                        "has bad type [ hint: see header ]")
                # 'D'elay matrix
                if self._hasDel:
                    self._D = np.zeros((self._inDN, 1), dtype=DNN.M_DTYPE)

        # --- update

        def _updIN(self):

            self._inN = self._cnnRef._R

            if isinstance(self._W, ndarray):

                self._inDN = self._delN*self._inN
                if self._W.shape[0] != self._outN or \
                        (self._inDN != 0 and self._W.shape[1] != self._inDN):
                    self._W = None
                else:
                    if self._D is None:
                        # 'D'elay matrix
                        if self._hasDel:
                            self._D = np.zeros((self._inDN, 1),
                                               dtype=DNN.M_DTYPE)
                    return

            self._D = None
            self.__initWD()

        def _updLW(self, W):

            if self._inN > 0:
                self._W = W
                self.__initWD()
            else:
                add = '(IW)' if (self._isIW) else ''
                DNN._raiseException(f"[ DNN.LW{add} '{self._id}' ]: "
                                    "is not initialized or set (with DNN.updIN) "
                                    "[ hint: revise your code ]")

        # --- sim

        def _sim(self, k, simRng, Q):

            ref = self._cnnRef

            if self._hasDel:
                slc = 0
                _q = 0
                for d in self._delay:
                    _q = k-d
                    if _q >= 0:
                        if isinstance(ref, DNN.IN):
                            p = ref._inp[simRng[_q]] if ref._extSimInp is None else \
                                ref._extSimInp[simRng[_q]]
                            self._D[slc*ref._R:slc *
                                    ref._R + ref._R, 0] = p[:, 0]
                        elif isinstance(ref, DNN.LAY):
                            p = ref._a[_q, :]
                            self._D[slc*ref._neuronN:slc*ref._neuronN +
                                    ref._neuronN, 0] = p[:, 0]
                    slc += 1
                self._Wp = self._W.dot(self._D)
            else:
                if isinstance(ref, DNN.IN):
                    p = ref._inp[simRng[k]] if ref._extSimInp is None else \
                        ref._extSimInp[simRng[k]]
                elif isinstance(ref, DNN.LAY):
                    p = ref._a[k, :]
                self._Wp = self._W.dot(p)
                pass

        # --- train

        def _get_p(self, t: int, rng) -> ndarray:

            #           T
            # get: p(t-d)

            if self._hasDel:
                ref = self._cnnRef
                slc = 0
                _q = 0
                p = np.zeros((self._delN * self._inN, 1),
                             dtype=DNN.M_DTYPE)
                for d in self._delay:
                    _q = t - d
                    if _q >= 0:
                        _p = ref._inp[rng[_q]]
                        p[slc * ref._R:slc * ref._R + ref._R, 0] = \
                            _p[:, 0]
                    slc += 1
                return p.transpose()
            else:
                return self._cnnRef.\
                    _inp[rng[t]].transpose()

        def _get_a(self, t: int) -> ndarray:

            #            T
            # get: a(t-d)

            if self._hasDel:
                ref = self._cnnRef
                slc = 0
                _q = 0
                a = np.zeros((self._delN*self._inN, 1), dtype=DNN.M_DTYPE)
                for d in self._delay:
                    _q = t-d
                    if _q >= 0:
                        _a = ref._a[_q, :]
                        a[slc*ref._neuronN:slc*ref._neuronN +
                          ref._neuronN, 0] = _a[:, 0]
                    slc += 1
                return a.transpose()
            else:
                return self._cnnRef._a[t, :].transpose()

        # --- prc/hlp

        def _reset(self, prc):

            if isinstance(self._cnnRef, DNN.IN):  # [ imp ]
                self._cnnRef._reset(prc)

            if self._hasDel:
                self._D.fill(0)
            # ...

    class TRG:  # 'T'a'RG'et

        _type_id = 'TRG'

        def __init__(self,
                     trg: list | ndarray
                     ):
            """
            `'T'a'RG'et`

            `trg` -> [ [target, .. `neuronN`], [ ... ], ... `Q` ] \n
             Note: `DNN.TRG` vectors lengths and sample size should be equal to
              the number of neurons `neuronN` in the current layer and sample
              size `Q` of the `DNN.IN`
            """

            self.__base: DNN = None
            self._layId = None
            self._trg = trg
            self._Q = 0
            self._R = 0

            self.__itsToNp()

        # --- init

        def _init(self, base, lay):

            self.__base = base
            lay._isOut = True
            self._layId = lay._id

            if lay._neuronN != self._R:
                DNN._raiseException(f"[ DNN.TRG '{lay._id}' ]: inconsistent 'R' of the 'trg' "
                                    "[ hint: must be equal to the number of neurons "
                                    f"in the layer ]")
            if self.__base._Q != self._Q:
                DNN._raiseException(f"[ DNN.TRG '{lay._id}' ]: inconsistent 'Q' of "
                                    "the 'trg' or 'DNN.IN'(s) is not set yet "
                                    "[ hint: check 'DNN.TRG' samples size or "
                                    "'DNN.IN' state ]")

        def __itsToNp(self):

            if isinstance(self._trg, ndarray):
                if self._trg.ndim == 0:
                    DNN._raiseException(f"[ DNN.TRG '{self._layId}' ]: 0D scalar "
                                        "array is not supported")

            if self._trg is not None and len(self._trg) > 0:
                self._trg = DNN._to_3d_array(self._trg, "DNN.TRG")
                self._Q = self._trg.shape[0]
                self._R = self._trg.shape[1]
            else:
                self._trg = []
                self._Q = 0
                self._R = 0

        # --- update

        def _updTRG(self, base, lay):

            self._init(base, lay)
            base._updNe()

        # --- prc/hlp

        def _print(self, prefix="--- "):

            print(f"\n{prefix}[ TRG: R:{self._R} Q:{self._Q} "
                  f"LAY:'{self._layId}']")
            print()
            npToStr(self._trg, head="[ trg ]: ", round=4,
                    printOut=True)

    class LAY:  # 'LAY'er

        _type_id = 'LAY'

        def __init__(self,
                     id: str,
                     cnn: list['DNN.LW'] = None,
                     b: float | int | list | str | None = None,
                     neuronN: int = 1,
                     isOut: bool = False,
                     target: 'DNN.TRG | None' = None,
                     tf: TF = TF.purelin
                     ):
            """
            `'LAY'er`

            `id`  -> sane `id` for clarity and connections resolving \n
            `cnn` -> connections to the layer \n
            `b` -> bias: [ must be floatXXX ]
             `<float | int>` -> all the same (=`b`) \n
             `<ndarray>` -> must be (neuronN x 1) or (1 x neuronN) \n
             `<list>` -> must be a 1D list, ex: [ 1, 2, ..., `neuronN` ] \n
             `<str>` -> 'no' or '-' means no bias \n
             `<None>`  -> set random \n
            `isOut` -> marks layer as an output one \n
            `target` -> attaching `target` to a layer
                        will also mark it as an output layer
            `tf` -> transfer function of the layer \n
            `neuronN` -> number of neurons of the layer
            """

            self.__base: DNN = None
            self._idx = 0
            self._id = id
            self._cnn: 'DNN.LW' = [] if cnn is None else cnn
            self._b = b
            self._neuronN = neuronN
            self._tf: TF = tf
            self._isOut = isOut
            self._target = target
            self._noBias = False

            self._n = None
            self._a = None
            self._e = None
            self._prf = 0

            self._extSimTrg = None
            self._skipSimTrg = False

        # --- init

        def _init(self, base, idx):
            self.__base = base
            self._idx = idx
            # checking the uniqueness of 'id':
            for inp in base._inputs:
                if inp._id == self._id:
                    DNN._raiseException(f"[ DNN.LAY '{self._id}' ]: not unique 'id' "
                                        "[ hint: check for 'DNN.IN' duplicate ]")
            for lay in base._layers:
                if lay != self and lay._id == self._id:
                    DNN._raiseException(f"[ DNN.LAY '{self._id}' ]: not unique 'id' "
                                        "[ hint: check for 'DNN.LAY' duplicate ]")
            self.__initCnn()
            self.__initb()
            self.__initn()
            self.__inita()
            if self._target is not None:
                self._target._init(base, self)

        def __initCnn(self):

            for cnn in self._cnn:
                ref = self.__getCnnRef(cnn._id)
                if ref is not None:
                    cnn._init(ref, self._neuronN)
                    if isinstance(ref, DNN.LAY):
                        if ref._idx >= self._idx and not cnn._hasDel:
                            DNN._raiseException(
                                f"[ DNN.LAY '{self._id}' ]: the '{cnn._id}' "
                                "connection must have the delay > 0 "
                                "[ hint: set the delay to at least '1' ]")
                else:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: no layer or input connection with this"
                        " 'id' was found [ hint: check DNN.(LW or IN).id ]")

        def __initb(self):

            #
            # b: ( neuronN x 1 ) col-vec
            #

            def check():
                if self._b.dtype != DNN.M_DTYPE:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: the extern 'b' has bad data-type"
                        " [ hint: DNN.M_DTYPE ]")
                if self._b.ndim == 1:
                    self._b = self._b.reshape(-1, 1)
                elif self._b.ndim == 2:
                    if self._b.shape[0] > 1 and self._b.shape[1] > 1:
                        DNN._raiseException(
                            f"[ DNN.LAY '{self._id}' ]: the extern 'b' has bad structure"
                            " [ hint: see header ]")
                    elif self._b.shape[1] > 1:
                        self._b = self._b.transpose()  # fix
                else:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: the extern 'b' has bad structure"
                        " [ hint: see header ]")
                if self._b.shape[0] != self._neuronN:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: the extern 'b' has bad structure"
                        " [ hint: see header ]")

            self._noBias = False

            if isinstance(self._b, (float, int)) and not isinstance(self._b, bool):
                v = self._b
                self._b = np.zeros((self._neuronN, 1), dtype=DNN.M_DTYPE)
                self._b.fill(v)
            elif isinstance(self._b, ndarray):
                check()
            elif isinstance(self._b, list):
                try:
                    arr = np.array(self._b, dtype=DNN.M_DTYPE)
                except Exception:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: the extern 'b' list has "
                        "invalid elements or shape"
                        " [ hint: must be a 1D list of length neuronN ]")
                if arr.ndim != 1:
                    DNN._raiseException(
                        f"[ DNN.LAY '{self._id}' ]: the extern 'b' list must be 1D"
                        " [ hint: ex: [ 1, 2, ..., neuronN ] ]")
                self._b = arr.reshape(-1, 1)
                check()
            elif self._b is None:
                self._b = np.zeros((self._neuronN, 1), dtype=DNN.M_DTYPE)
                fillRand(self._b)
            elif isinstance(self._b, str) and (self._b == 'no' or self._b == '-'):
                self._noBias = True
                self._b = None
            else:
                DNN._raiseException(f"[ DNN.LAY '{self._id}' ]: the extern 'b' has bad type"
                                    " [ hint: see header ]")

        def __initn(self):

            self._n = np.zeros(
                (self.__base._Q if self.__base._simQ is None
                 else self.__base._simQ,
                 self._neuronN, 1), dtype=DNN.M_DTYPE)

        def __inita(self):

            self._a = np.zeros(
                (self.__base._Q if self.__base._simQ is None
                 else self.__base._simQ,
                 self._neuronN, 1), dtype=DNN.M_DTYPE)

        # --- update

        def _updIN(self):

            for cnn in self._cnn:
                ref = self.__getCnnRef(cnn._id)
                if isinstance(ref, DNN.IN):
                    cnn._updIN()

            self.__initn()
            self.__inita()

            # clear stale target if Q changed
            if self._target is not None and self._target._Q != self.__base._Q:
                self._target = None

        def _updTRG(self, base, trg):

            # just init new
            self._target = DNN.TRG(trg)
            self._target._updTRG(base, self)

        def _updLW(self, W):

            for cnn in self._cnn:
                cnn._updLW(W)

        def _updB(self, b):

            self._b = b
            self.__initb()

        # --- sim

        def _sim(self, k, simRng, Q):
            # LW
            for cnn in self._cnn:
                cnn._sim(k, simRng, Q)
            # summ n
            _n = self._n[k, :]
            for cnn in self._cnn:
                _n += cnn._Wp
            # n = n + b
            if not self._noBias:
                _n += self._b
            # a
            self._a[k, :, 0] = self._tf(_n)[:, 0]
            # e
            if self._isOut and k == Q-1:  # batch
                trg = None
                if self._skipSimTrg:
                    return
                if self._extSimTrg is not None:
                    trg = self._extSimTrg
                elif self._target is not None:
                    trg = self._target._trg
                if trg is not None:
                    self._e = trg-self._a
                    self._prf = pow(self._e, 2).sum()
                    pass

        def _print(self, i, prefix=""):

            print(f"\n{prefix}[ LAY:{i+1} id:'{self._id}'"
                  f" neuron:{self._neuronN}"
                  f" connect:{len(self._cnn)}"
                  f" fun:'{self._tf()}'"
                  f" {'out' if self._isOut else '' } ]")

            C = len(self._cnn)
            c = 0
            while (c < C):
                cnn = self._cnn[c]
                add = ""
                if isinstance(cnn._cnnRef, DNN.IN):
                    L = f"IW"
                    add = f" R:{cnn._cnnRef._R} Q:{cnn._cnnRef._Q}"
                elif isinstance(cnn._cnnRef, DNN.LAY):
                    L = "LW"
                if self._id == cnn._id:
                    rec = "(rec)"
                else:
                    rec = ""
                print(f"\n[ {c+1}:CNN:{L} from{rec}:'{cnn._id}'"
                      f"{add} delay:{cnn._delay}"
                      " ]:")
                if isinstance(cnn._W, ndarray):
                    npToStr(cnn._W, f"W:{getDim(cnn._W,True)}  ", round=4,
                            printOut=True)
                else:
                    print("W:(0x0) [] (not set)")

                c += 1

        # --- train

        def _getLW(self, l, m) -> ndarray | None:
            # l - to , m - from ( i think )

            for cnn in l._cnn:
                if cnn._id == m._id:
                    return cnn._W
            for cnn in m._cnn:
                if cnn._id == l._id:
                    return cnn._W
            return None

        def _get_dtype(self):
            return DNN.M_DTYPE

        # --- prc/hlp

        def _reInit_an(self):
            self.__initn()
            self.__inita()

        def __getCnnRef(self, id: str) -> 'DNN.IN | DNN.LAY | None':

            for inp in self.__base._inputs:
                if inp._id == id:
                    return inp
            for inp in self.__base._layers:
                if inp._id == id:
                    return inp
            return None

        def _reset(self, prc, reset_an=False):

            # case after simulation, that can change
            # _a, _n sizes
            if reset_an:
                self._n = None
                self._a = None

            if self._n is not None:
                self._n.fill(0)
            else:
                self.__initn()
            if self._a is not None:
                self._a.fill(0)
            else:
                self.__inita()
            self._e = None
            self._prf = 0
            self._extSimTrg = None
            self._skipSimTrg = False

            for cnn in self._cnn:
                cnn._reset(prc)
            # ...

    # --- init

    def __init__(self,
                 inputs: list[IN],
                 layers: list[LAY],
                 dataDivRat: list | None = None,
                 seed: int | None = None
                 ):
        """
        `'D'ynamic 'N'eural 'N'etwork`

        `inputs`  -> see `IN`  \n
        `layers`  -> see `LAY` \n
        `dataDivRat` -> None or [ train, test[opt|0], validation[opt]]
         note: train + test + validation = 1
        `seed` -> optional `<int>` random seed for reproducible initial weights,
         biases, and `dataDivRat` splits (if `None`, uses current `np.random` state)
        """

        if len(inputs) == 0:
            DNN._raiseException("[ DNN ]: bad 'inputs' "
                                "[ hint: cannot be empty ]")
        if len(layers) == 0:
            DNN._raiseException("[ DNN ]: bad 'layers' "
                                "[ hint: cannot be empty ]")

        if seed is not None:
            np.random.seed(seed)

        self._inputs = inputs
        self._layers = layers
        self.__dataDivRat = dataDivRat
        self._I = len(self._inputs)
        self._M = len(self._layers)
        self._Q = None
        self._Ne = None

        self._trainRng = None
        self._testRng = None
        self._validRng = None

        self._SO = None

        # sim
        self._simQ = None

        for idx, inp in enumerate(self._inputs):
            inp._init(self, idx)
        for idx, lay in enumerate(self._layers):
            lay._init(self, idx)

        self.__checkNet()
        self._updNe()
        self.__dataDiv()
        self.__getSO()

    def __checkNet(self):

        # check: at least one output layer
        has_out = False
        for lay in self._layers:
            if lay._isOut:
                has_out = True
                break
        if not has_out:
            DNN._raiseException("[ DNN ]: no output layer was found "
                                "[ hint: set 'isOut=True' or attach 'target=DNN.TRG(...)' ]")

        # check: every DNN.IN is connected to at least one layer
        for inp in self._inputs:
            is_connected = False
            for lay in self._layers:
                for cnn in lay._cnn:
                    if cnn._isIW and cnn._id == inp._id:
                        is_connected = True
                        break
                if is_connected:
                    break
            if not is_connected:
                DNN._raiseException(
                    f"[ DNN.IN '{inp._id}' ]: input is not connected to any layer "
                    f"[ hint: add DNN.LW('{inp._id}') to a layer's 'cnn' ]"
                )

        # check: every layer has incoming connections, and non-output layers
        # feed forward
        for lay in self._layers:
            if len(lay._cnn) == 0:
                DNN._raiseException(
                    f"[ DNN.LAY '{lay._id}' ]: layer has no incoming connections "
                    "[ hint: check 'cnn' argument ]"
                )

            if not lay._isOut:
                has_out_cnn = False
                for other in self._layers:
                    if other != lay:
                        for cnn in other._cnn:
                            if not cnn._isIW and cnn._id == lay._id:
                                has_out_cnn = True
                                break
                    if has_out_cnn:
                        break
                if not has_out_cnn:
                    DNN._raiseException(
                        f"[ DNN.LAY '{lay._id}' ]: non-output layer is not connected to any other layer "
                        "[ hint: connect it to another layer or set 'isOut=True' ]"
                    )

    def __dataDiv(self):

        if self._Q is not None:
            if self.__dataDivRat is None:
                self._trainRng = np.array(range(0, self._Q, 1))
            else:
                l = len(self.__dataDivRat)
                if l == 1:
                    trainPerc = self.__dataDivRat[0]
                    if trainPerc != 1:
                        DNN._raiseException("[ DNN ]: bad 'dataDivRat' "
                                            "[ hint: must be '1' ]")
                    self._trainRng = np.array(range(0, self._Q, 1))
                elif l == 2:
                    if not np.isclose(sum(self.__dataDivRat), 1.0):
                        DNN._raiseException("[ DNN ]: bad 'dataDivRat' "
                                            "[ hint: 'train + test' must be '1' ]")
                    testPerc = self.__dataDivRat[1]
                    testVal = round(testPerc*self._Q)
                    numTrain = self._Q-testVal
                    all = np.random.permutation(self._Q)
                    self._trainRng = np.sort(all[0:numTrain])
                    self._testRng = np.sort(all[numTrain:numTrain + testVal])
                elif l == 3:
                    if not np.isclose(sum(self.__dataDivRat), 1.0):
                        DNN._raiseException("[ DNN ]: bad 'dataDivRat' "
                                            "[ hint: 'train + test + validation' must"
                                            " be '1' ]")
                    testPerc = self.__dataDivRat[1]
                    valPerc = self.__dataDivRat[2]
                    numTest = round(testPerc*self._Q)
                    numVal = round(valPerc*self._Q)
                    numTrain = self._Q-numTest-numVal
                    all = np.random.permutation(self._Q)
                    self._trainRng = np.sort(all[0:numTrain])
                    self._testRng = np.sort(all[numTrain:numTrain + numTest])
                    self._validRng = np.sort(all[numTrain+numTest:
                                                 numTrain + numTest + numVal])
                else:
                    DNN._raiseException("[ DNN ]: bad 'dataDivRat'"
                                        " [ hint: see header ]")
            self._updNe()

    def __getSO(self):
        """
        Compute Simulation Order (SO)
        - Iterates layers in definition order (_idx).
        - Recursively schedules zero-delay source layers on demand before
          scheduling the dependent layer.
        """
        UNVISITED, VISITING, VISITED = 0, 1, 2
        state = {lay: UNVISITED for lay in self._layers}
        self._SO = []

        def visit(lay):
            if state[lay] == VISITED:
                return
            if state[lay] == VISITING:
                DNN._raiseException(
                    f"[ DNN '{lay._id}' ]: zero-delay loop detected in layer connections "
                    "[ hint: every feedback loop must contain at least one "
                    "connection with delay > 0 ]"
                )

            state[lay] = VISITING

            # gather zero-delay source layers sorted by their
            # definition order (_idx)
            zero_del_srcs = []
            for cnn in lay._cnn:
                if isinstance(cnn._cnnRef, DNN.LAY) and not cnn._hasDel:
                    if cnn._cnnRef not in zero_del_srcs:
                        zero_del_srcs.append(cnn._cnnRef)
            zero_del_srcs.sort(key=lambda l: l._idx)

            for src in zero_del_srcs:
                visit(src)

            state[lay] = VISITED
            self._SO.append(lay)

        for lay in self._layers:
            visit(lay)

    def _updNe(self, Q: int | None = None):
        # matlab analog of 'Ne' that used in:
        # perf/Ne, dWb/Ne, ...
        if Q is None:
            if self._simQ is not None:
                Q = self._simQ
            elif self._trainRng is not None:
                Q = len(self._trainRng)
            else:
                Q = self._Q
        if Q is None:
            self._Ne = 1
            return
        sz = 0
        tot = 0
        for lay in self._layers:
            if lay._isOut:
                sz += lay._neuronN * Q
                tot += 1
        # note: i use 'tot' as divider to average result in
        #       multiple output networks [ my approach ]
        self._Ne = int(sz / tot if sz > 0 and tot > 0 else 1)

    # --- drv

    def _drvSimReset(self, rng=None) -> bool:

        self.__reset('train')
        if rng is not None and len(rng) != self._Q:
            Q = len(rng)
            for lay in self._layers:
                if lay._isOut and lay._target is not None:
                    it = np.zeros_like(lay._a)
                    it[:Q] = lay._target._trg[rng]
                    lay._extSimTrg = it

    def _drvSimNext(self, t: int, rng,
                    everyKeClc=False) -> bool:
        Q = len(rng)
        is_last_step = (t == Q - 1)

        for lay in self._SO:
            lay._sim(t, rng, Q)
            if lay._isOut:
                if everyKeClc and not is_last_step:
                    trg = lay._extSimTrg if lay._extSimTrg is not None else \
                        (lay._target._trg if lay._target is not None else None)
                    if trg is not None:
                        lay._e = trg - lay._a
                        # zeroes rest
                        lay._e[t + 1:] = 0
                    else:
                        if lay._e is None:
                            lay._e = np.zeros_like(lay._a)
                        else:
                            lay._e.fill(0)

        return is_last_step

    # --- prc/hlp

    def __reset(self, prc):

        reset_an = self._simQ is not None
        self._simQ = None

        for lay in self._layers:
            lay._reset(prc, reset_an=reset_an)

    def _get_dtype(self):
        return DNN.M_DTYPE

    # public:

    def sim(self,
            inp:  list | ndarray | str | None = None,
            trg:  list | ndarray | None = None,
            prnt: str = 'short',
            ret: str = '') -> list[ndarray]:
        """
        `Simulate DNN-network`

        `inp`(input):
         `<list>` -> [ it:[[[i,.. R],..Q],'inp-id'], [it], ... ]
           ('R' must match 'DNN.IN.R' and 'Q' must match across every 'it') \n
         `<ndarray>` -> shortcut for single-input network (same as [[inp, 'inp-id']]) \n
         `<str>`  -> 'train', 'test' or 'valid' predefined set to be used \n
         `<None>` -> a complete (full) predefined set will be used
           ( train + test + valid ) \n
         `trg`(target): 
         `<list>`-> [ it:[[[t,.. neuronN],..Q],'lay-id'], [it], ... ]
          ('neuronN' must match 'DNN.LAY.neuronN' and 'Q' must match across every 'it') \n
         `<ndarray>` -> shortcut for single-output network (same as [[trg, 'out-lay-id']]) \n
         `<None>` -> if 'sim-Q' != 'init-Q' `trg` not used at all; else
           initial 'DNN.TRG' is used ( `trg` is used only to show performance and e-sum )

        `prnt` -> ''(no print) or 'short' or 'more' \n
        `ret`  -> ''(last) or 'full' -> all samples  [ lay1[a], lay2[a], ... layM] (only out)
          ( `ret` must be used immediately or copied, otherwise
            it may become invalid if train/sim/upd/.. is called )

        ---
         Note: concept of 'init-Q' ('Q' that is defined when DNN is created or updated via `updIN`) \n

            if `inp` is set with the same sample size (`inp-Q` == `init-Q`)
              or not set at all -> `init-Q` is preserved \n

            else `init-Q` is temporarily overridden by simulation-Q (`sim-Q` = `inp-Q`),
             !!! and you must set all other `inp`s and every `trg` explicitly (by id)
              with `inp-Q` == `trg-Q` == `sim-Q`, otherwise an exception is raised !!!

        ---
        Notes:\n
        `inp` as numpy:
        ex:
         [ it:[[ (Q,R,1) | (Q,R,) ,'inp-id'], [it], ... ]
         [ it:[[ [ (R,1) | (R,) ],..Q],'inp-id'], [it], ... ]

        `trg`: as numpy
         [ it:[[ (Q,neuronN,1) | (Q,neuronN,),'lay-id'], [it], ... ]
         [ it:[[ [ (neuronN,1) | (neuronN,) ],..Q],'lay-id'], [it], ... ]

        ---
        Examples:

        ```python
        # 1. Single-input / single-output network (R=3, neuronN=1):
        dnn = DNN(
            [DNN.IN('in1', [[1, 2, 3], [4, 5, 6]])],
            [DNN.LAY('out', [DNN.LW('in1')], neuronN=1, isOut=True,
                     target=DNN.TRG([[0.5], [1.0]]))]
        )

        dnn.sim()                                 # full dataset, short print, last output
        dnn.sim('test', prnt='more', ret='full')  # test split, verbose print, all outputs

        # Raw list syntax (Q=2, R=3, neuronN=1):
        dnn.sim([[[[1, 2, 3], [4, 5, 6]], 'in1']])
        dnn.sim([[[[1, 2, 3], [4, 5, 6]], 'in1']], [[[[0.5], [1.0]], 'out']])

        # Single-I/O ndarray shortcut:
        X = np.array([[1, 2, 3], [4, 5, 6]])
        T = np.array([[0.5], [1.0]])
        dnn.sim(X, prnt='')
        dnn.sim(X, T)

        # 2. Multi-input / multi-output network (in1: R=2, in2: R=3 -> out1: N=1, out2: N=2):
        dnn2 = DNN(
            [DNN.IN('in1', [[1, 2], [3, 4]]), DNN.IN('in2', [[5, 6, 7], [8, 9, 10]])],
            [DNN.LAY('out1', [DNN.LW('in1')], neuronN=1, isOut=True, target=DNN.TRG([[0.1], [0.2]])),
             DNN.LAY('out2', [DNN.LW('in2')], neuronN=2, isOut=True, target=DNN.TRG([[0.3, 0.4], [0.5, 0.6]]))]
        )

        dnn2.sim([[[[1, 2], [3, 4]], 'in1'], [[[5, 6, 7], [8, 9, 10]], 'in2']],
                 [[[[0.1], [0.2]], 'out1'], [[[0.3, 0.4], [0.5, 0.6]], 'out2']], ret='full')
        ```

        """

        def badArg(arg='inp', msg=''):
            DNN._raiseException(f"[ DNN.sim ]: bad argument for '{arg}' "
                                f"[ hint: {'see header' if msg=='' else msg} ]")

        def checkErr():
            # check INs
            for inp in self._inputs:
                if inp._Q == 0:
                    DNN._raiseException(f"[ DNN.sim ]: 'DNN.IN' with id:'{inp._id}' "
                                        "is not initialized or set (with DNN.updIN) "
                                        "[ hint: revise your code ]")
            # check prnt/ret
            if prnt != '' and prnt != 'short' and prnt != 'more':
                badArg('prnt')
            if ret != '' and ret != 'full':
                badArg('ret')

        def getInpLayById(id, inpLayArr):

            for x in inpLayArr:
                if x._id == id:
                    return x
            return None

        def inpCheckAndFit(inp, _inp) -> ndarray:

            arr = DNN._to_3d_array(inp, f"DNN.sim [ inp:'{_inp._id}' ]")
            Q, R, _ = arr.shape
            if Q == 0 or R == 0:
                DNN._raiseException(f"[ DNN.sim [ inp:'{_inp._id}' ] ]: "
                                    "empty 'inp' is not allowed")

            if _inp._R != R:
                DNN._raiseException(f"[ DNN.sim [ inp:'{_inp._id}' ] ]: "
                                    "inconsistent 'inp-R' "
                                    "[ hint: check 'R' in 'DNN.IN' and 'inp-R' ]")
            if self._simQ is None:
                self._simQ = Q
            elif self._simQ != Q:
                DNN._raiseException(f"[ DNN.sim [ inp:'{_inp._id}' ] ]: "
                                    "inconsistent 'inp-Q' [ hint: "
                                    f"'inp-Q'({Q}) != 'sim-Q'({self._simQ}) (see head) ]")

            return arr

        def trgCheckAndFit(lay, base, trg) -> ndarray:

            arr = DNN._to_3d_array(trg, f"DNN.sim [ trg:'{lay._id}' ]")
            Q, R, _ = arr.shape
            if Q == 0 or R == 0:
                DNN._raiseException(f"[ DNN.sim [ trg:'{lay._id}' ] ]: "
                                    "empty 'trg' is not allowed")

            if lay._neuronN != R:
                DNN._raiseException(f"[ DNN.sim [ trg:'{lay._id}' ] ]: "
                                    "inconsistent 'trg-R' of the 'trg' "
                                    f"[ hint: must be equal to the "
                                    "number of neurons in the layer (neuronN) ]")
            if base._simQ is None:
                exc = base._Q != Q
                t = f"'init-Q'({base._Q})"
            else:
                exc = base._simQ != Q
                t = f"'sim-Q'({base._simQ})"
            if exc:
                DNN._raiseException(f"[ DNN.sim [ trg:'{lay._id}' ] ]: "
                                    "inconsistent 'trg-Q' [ hint: "
                                    f"'trg-Q'({Q}) != {t} (see head) ]")

            return arr

        skipPerf = False

        def checkAndSetTrg():

            nonlocal trg

            if trg is not None:

                # convenience shortcut for single-output ndarray
                out_layers = [lay for lay in self._layers if lay._isOut]
                if isinstance(trg, ndarray) and len(out_layers) == 1:
                    trg = [[trg, out_layers[0]._id]]

                if len(trg) == 0:
                    badArg('trg', msg="empty")

                for it in trg:
                    if not isinstance(it, (list, tuple)) or len(it) != 2:
                        badArg('trg')
                    _lay = getInpLayById(it[1], out_layers)
                    if _lay is None:
                        badArg('trg', msg="bad: [..,[[..],->'out-lay-id'],..]")
                    else:
                        _lay._extSimTrg = \
                            trgCheckAndFit(_lay, self, it[0])

            # check Q inconsistencies:
            for lay in self._layers:
                if lay._isOut:
                    if lay._extSimTrg is not None:
                        Q = len(lay._extSimTrg)
                        if self._simQ is not None and self._simQ != Q:
                            DNN._raiseException(f"[ DNN.sim [ trg:'{lay._id}' ] ]: "
                                                "inconsistent 'trg-Q' "
                                                f"[ hint: 'trg-Q'({Q}) != "
                                                f"'sim-Q'({self._simQ}) (see head) ]")
                    elif lay._target is None or (self._simQ is not None
                                                 and self._simQ != lay._target._Q):
                        lay._skipSimTrg = True
                        nonlocal skipPerf
                        skipPerf = True

        checkErr()
        self.__reset('sim')

        # convenience shortcut for single-input ndarray
        if isinstance(inp, ndarray) and len(self._inputs) == 1:
            inp = [[inp, self._inputs[0]._id]]

        inpType = ''

        if isinstance(inp, list):

            if len(inp) == 0:
                badArg(msg="empty")

            for it in inp:
                if not isinstance(it, (list, tuple)) or len(it) != 2:
                    badArg()
                _inp = getInpLayById(it[1], self._inputs)
                if _inp is None:
                    badArg(msg="bad: [..,[[..],->'id'],..]")
                else:
                    _inp._extSimInp = \
                        inpCheckAndFit(it[0], _inp)

            # check Q inconsistencies:
            Q = self._simQ
            for _inp in self._inputs:
                if _inp._extSimInp is None:
                    if _inp._Q != Q:
                        DNN._raiseException(f"[ DNN.sim [ DNN.IN:'{_inp._id}' ] ]: "
                                            "inconsistent 'Q' "
                                            f"[ hint: 'Q'({_inp._Q}) != 'sim-Q'({Q}) "
                                            "(see head) ]")
                else:
                    Q = len(_inp._extSimInp)
                    if Q != self._simQ:
                        DNN._raiseException(f"[ DNN.sim [ inp:'{_inp._id}' ] ]: "
                                            "inconsistent 'inp-Q' "
                                            f"[ hint: 'inp-Q'({Q}) != 'sim-Q'({self._simQ}) "
                                            "(see head) ]")
            for _lay in self._layers:
                _lay._reInit_an()

            checkAndSetTrg()
            k = 0
            Q = self._simQ
            simRng = np.array(range(0, Q, 1))
            while k < Q:
                for lay in self._SO:
                    lay._sim(k, simRng, Q)
                k += 1
            inpType = 'manual'

        elif isinstance(inp, str):
            arr = None
            if inp == 'train':
                arr = self._trainRng
            elif inp == 'test':
                arr = self._testRng
            elif inp == 'valid':
                arr = self._validRng
            if arr is None:
                badArg(msg="it seems you forgot to use 'dataDivRat' "
                       f"when 'DNN' was created or '{inp}' is not valid argument")

            Q = len(arr)
            inpType = inp

            # manual inp/trg generation:
            if Q != self._Q:

                self._simQ = Q

                for _inp in self._inputs:
                    it = np.empty((Q, _inp._R, 1), dtype=DNN.M_DTYPE)
                    for i, x in enumerate(arr):
                        it[i] = _inp._inp[x]
                    _inp._extSimInp = it

                for _lay in self._layers:
                    _lay._reInit_an()
                    if _lay._isOut and _lay._target is not None:
                        it = np.empty((Q, _lay._neuronN, 1), dtype=DNN.M_DTYPE)
                        for i, x in enumerate(arr):
                            it[i] = _lay._target._trg[x]
                        _lay._extSimTrg = it
                # [imp]
                arr = np.array(range(0, Q, 1))

            checkAndSetTrg()
            k = 0
            Q = len(arr)
            while k < Q:
                for lay in self._SO:
                    lay._sim(k, arr, Q)
                k += 1

        elif inp is None:

            checkAndSetTrg()
            arr = np.array(range(0, self._Q, 1))
            k = 0
            Q = len(arr)
            while k < Q:
                for lay in self._SO:
                    lay._sim(k, arr, Q)
                k += 1
            inpType = 'full'
        else:
            badArg()

        if prnt != '':
            print(
                f"\n--- --- --- --- [ DNN.sim [ '{inpType}' '{prnt}' ] Q:{Q} ]")
            for lay in self._layers:
                if lay._isOut:
                    if prnt == 'short':
                        print(
                            f"\n--- --- [ lay: '{lay._id}' out {getDim(lay._a,True)} ]")
                        if lay._a.shape[0] > 0:
                            print(
                                f"last output: {npToStr([lay._a[lay._a.shape[0]-1]], round=4)}")
                        else:
                            print("last output: []")
                        if not skipPerf and lay._e is not None:
                            print(
                                f"[ prf: {lay._prf/self._Ne} esum: "
                                f"{np.round(np.sum(lay._e),6)} ]")
                    else:
                        print(
                            f"\n--- --- [ lay: '{lay._id}' out {getDim(lay._a,True)} ]")
                        npToStr(lay._a, printOut=True, round=4)
                        if not skipPerf and lay._e is not None:
                            print(
                                f"[ prf: {lay._prf/self._Ne} esum: "
                                f"{np.round(np.sum(lay._e),6)} ]")
            print(f"\n--- --- --- ---")

        _ret = []

        if ret == 'full':
            for lay in self._layers:
                if lay._isOut:
                    _ret.append(lay._a)

        if ret == '':
            for lay in self._layers:
                if lay._isOut:
                    if lay._a.shape[0] > 0:
                        _ret.append(lay._a[lay._a.shape[0]-1])
                    else:
                        _ret.append(lay._a)

        return _ret

    def clcPerf(self, clc=True) -> \
            tuple[float | int | list, float | int | list, float | int | list]:
        """
        Calculate MSE performance (`MSE = 1/(Q * N) ∑ (t - a)^2`) across train, 
        test, and validation splits.

        Returns `(trainPrf, testPrf, validPrf)`:
         - if `clc = False`: each element is `[[prf, om-idx], ...]` (or `0` if 
           split is not set/empty)
         - if `clc = True` (default): each element is the mean MSE across all 
           output layers with targets

        `om` -> output layer with target (may be multiple)
        """

        for inp in self._inputs:
            if inp._Q == 0:
                DNN._raiseException(f"[ DNN.clcPerf ]: 'DNN.IN' with id:'{inp._id}' "
                                    "is not initialized or set (with DNN.updIN) "
                                    "[ hint: revise your code ]")

        out_layers = [lay for lay in self._layers if lay._isOut
                      and lay._target is not None]
        num_out = len(out_layers)

        def eval_split(rng):

            Q = len(rng)
            if Q == 0:
                return 0 if clc else []

            self.__reset('clcPerf')

            if Q != self._Q:
                for lay in out_layers:
                    it = np.zeros_like(lay._a)
                    it[:Q] = lay._target._trg[rng]
                    lay._extSimTrg = it

            for k in range(Q):
                for lay in self._SO:
                    lay._sim(k, rng, Q)

            prf = []
            for lay in out_layers:

                ne_split = (lay._neuronN * Q) if num_out > 0 else 1
                prf.append([lay._prf / ne_split, lay._idx])

            if clc:
                return sum(it[0] for it in prf) / num_out if num_out > 0 else 0
            return prf

        trainPrf = eval_split(
            self._trainRng) if self._trainRng is not None else 0
        testPrf = eval_split(self._testRng) if self._testRng is not None else 0
        validPrf = eval_split(
            self._validRng) if self._validRng is not None else 0

        return trainPrf, testPrf, validPrf

    def train(self, ta: TAI, prnt: bool = True,
              showTrainGraph: bool = True) -> tuple:
        """
        Train current network

        ---
        `ta`: TAI ( training algorithms )
          - `TA.SGD`: (Standard Gradient Descent Methods) \n
                - `BGD`: Basic Gradient Descent  [ matlab: 'traingd' ]
                - `GDM`: Gradient Descent with Momentum [ matlab: 'traingdm' ]
                - `GDMA`: Gradient Descent with Momentum & Adaptive Learning Rate \
                  [ matlab: 'traingda' if mc=0 else 'traingdx' ]
                - `RBP`: Resilient Backpropagation [ 'trainrp' ]
          - `TA.NO`: (Numerical Optimization)
                - `LM`: Levenberg-Marquardt [ 'trainlm' ]
                - `BR`: Bayesian Regularization [ 'trainbr' ]
                - `QN`: BFGS Quasi-Newton [ 'trainbfg' ]
          - `TA.CGM`: (Conjugate Gradient Methods)
                - `SCG`: Scaled Conjugate Gradient [ 'trainscg' ]
                - `PBR`: Powell-Beale Restarts [ 'traincgb' ]
                - `FRU`: Fletcher-Reeves Updates [ 'traincgf' ]
                - `PRU`: Polak-Ribiére Updates [ 'traincgp' ]

        """

        if not isinstance(ta, TAI):
            DNN._raiseException("[ DNN.train ]: bad argument for 'ta' "
                                "[ hint: expected an instance of 'TAI' (ex: TA.SGD.BGD()) ]")
        for inp in self._inputs:
            if inp._Q == 0:
                DNN._raiseException(f"[ DNN.train ]: 'DNN.IN' with id:'{inp._id}' "
                                    "is not initialized or set (with DNN.updIN) "
                                    "[ hint: revise your code ]")
        if not any(lay._isOut and lay._target is not None for lay in self._layers):
            DNN._raiseException("[ DNN.train ]: no output layer with 'DNN.TRG' was found "
                                "[ hint: set 'target=DNN.TRG(...)' or call 'DNN.updTRG' ]")

        end = ta.epoch
        cmmData = []
        dynData = []
        validTestData = [[], [], 0]
        curEpoch = 0
        totValidFail = 0

        def collectGraphData():
            cmmData.append([trainPrf, grad])
            if _dynData is not None:
                dynData.append(_dynData)
            if self._validRng is not None:
                validTestData[0].append(validPrf)
            if self._testRng is not None:
                validTestData[1].append(testPrf)

        stt, trainPrf, testPrf, validPrf, grad, dynVar, \
            _dynData, infoStr = ta.init(self)  # [ k = 0 ]

        hasValid = (ta.max_fail is not None and self._validRng is
                    not None and len(self._validRng) > 0)
        if hasValid:
            bestValidPrf = validPrf
            bestWb = TA.DRV._clc_Xv(self).copy() if hasValid else None
            totValidFail = 0

        if showTrainGraph:
            collectGraphData()

        if prnt:
            print(
                f"\n--- --- [ DNN.train [ {ta.shortName()} ] epoch:{ta.epoch} ]\n")
            print(f"dataDivRat: {self.__dataDivRat}")
            print(infoStr)

        stT = datetime.now()
        k = 1
        while k <= end:

            stt, trainPrf, testPrf, validPrf, grad, _dynData = ta.next(k)

            if showTrainGraph:
                collectGraphData()

            if prnt:
                div = int(np.sqrt(k*0.5))
                if div == 0:
                    div = 1
                if k % div == 0 or k == end:
                    progressBar(100 if k == end else k,
                                100 if k == end else end,
                                "Progress:")
            # STT_PERF_INF
            if not np.isfinite(trainPrf):
                stt = TAI.STT_PERF_INF
            # STT_GRAD_INF
            elif not np.isfinite(grad):
                stt = TAI.STT_GRAD_INF
            # STT_GOAL:
            elif trainPrf < ta.goal:
                stt = TAI.STT_GOAL
            # STT_GRAD:
            elif grad < ta.min_grad:
                stt = TAI.STT_GRAD
            # STT_EPOCH:
            elif k == end:
                stt = TAI.STT_EPOCH
            # STT_VALID:
            elif hasValid:
                if validPrf < bestValidPrf:
                    bestValidPrf = validPrf
                    totValidFail = 0
                    validTestData[2] = k
                    bestWb = TA.DRV._clc_Xv(self).copy()
                elif validPrf > bestValidPrf:
                    totValidFail += 1
                    if totValidFail >= ta.max_fail:
                        stt = TAI.STT_VALID

            curEpoch = k

            if stt == TAI.STT_GOAL or stt == TAI.STT_GRAD or stt == TAI.STT_VALID \
                    or stt == TAI.STT_PERF_INF or stt == TAI.STT_GRAD_INF \
                or stt == TAI.STT_TA_BRK:
                if prnt:  # upd last
                    progressBar(k, end, "Progress:")
                break
            k += 1

        if hasValid and bestWb is not None and stt in (
            TAI.STT_VALID, TAI.STT_EPOCH, TAI.STT_GRAD, TAI.STT_TA_BRK, TAI.STT_GOAL
        ):
            # fallback to valid epoch
            if validPrf < bestValidPrf:  # take last
                validTestData[2] = curEpoch
            else:  # fallback
                TA.DRV._setWb(self, bestWb)
                _, _, validPrf = self.clcPerf()

        elapsed_time = datetime.now() - stT

        if prnt:
            print("\n")
            addMsg = ta.taSpecOut()
            if addMsg != "":
                print(addMsg)
            if stt == TAI.STT_PERF_INF:
                print(f"trainPrf: {Col.FGYELLOW}{trainPrf}{Col.ENDC}")
            elif stt == TAI.STT_GOAL:
                print(f"trainPrf: {Col.FGGREEN}{trainPrf}{Col.ENDC}")
            else:
                print(f"trainPrf: {trainPrf}")
            print(f"testPrf: {testPrf}")
            if not hasValid:
                print(f"validPrf: {validPrf}")
            else:
                print(f"validPrf: {validPrf} {Col.FGGREEN}[ best epoch: {validTestData[2]} ]"
                      f"{Col.ENDC}")
            if stt == TAI.STT_GRAD_INF or stt == TAI.STT_GRAD:
                print(f"grad: {Col.FGYELLOW}{grad}{Col.ENDC}")
            else:
                print(f"grad: {grad}")
            print(f"epoch: {curEpoch}")
            print(f"status: {ta.sttToStr(stt,True)}")
            if stt == TAI.STT_PERF_INF or stt == TAI.STT_GRAD_INF:
                DNN._printWrn("⚠  Training is not possible with the current "
                              "neural network architecture or/and training parameters")
            print(f"elapsed: {elapsed_time}")
            print("\n--- --- --- ---")

        if showTrainGraph:
            trainGraph(cmmData, dynVar, dynData, validTestData,
                       f'DNN-Train: [ {ta.shortName()} [ {ta.sttToStr(stt)} ] ]',
                       "DNN-Train")

        return stt, trainPrf, testPrf, validPrf, grad, elapsed_time

    def outTrgCorrGraph(self, inp: str = 'full', alwaysByNeuron: bool = False,
                        style: str = "line",
                        classNames: list[str] | None = None):
        """ 
        Show ( network outputs vs targets ) correlation graph

        `inp` -> 'train' | 'test' | 'valid' | 'full' (def) \n
        `alwaysByNeuron` -> if True, plot every output neuron in its own row even
          for neuronN <= 3 \n
        `style` -> 'line' | 'dot' \n
        `classNames` -> optional list mapping neuron indices (0 .. neuronN-1) 
         to readable names for axes/ylabels
        """

        corIt = []
        self.sim(inp if inp != 'full' else None, prnt='')

        Q = 0
        for lay in self._layers:
            if lay._isOut:
                trg = lay._extSimTrg if lay._extSimTrg is not None else \
                    (lay._target._trg if lay._target is not None else None)
                if trg is None or lay._e is None:
                    continue

                Q = len(lay._a)
                corIt.append(CorrGraphIt(
                    out=lay._a,
                    trg=trg,
                    e=lay._e,
                    style=style,
                    layTxt=f"out({lay._neuronN}): '{lay._id}'",
                    classNames=classNames
                ))

        if len(corIt) == 0:
            DNN._raiseException(
                "[ DNN.outTrgCorrGraph ]: no output layer with 'DNN.TRG' was found "
                "[ hint: set 'target=DNN.TRG(...)' or call 'DNN.updTRG' ]"
            )

        corrGraph(
            corIt,
            winTxt=f"DNN: Output vs Target Correlation [ '{inp}' ({Q}) ]",
            alwaysByNeuron=alwaysByNeuron
        )

    def regressionGraph(self):
        """
        Show MATLAB `plotregression`-style Regression Graph across dataset splits.

        Simulates the network on every active split (`train`, `test`, `valid`, and
        `full` when multiple splits exist) and plots linear regression fits of
        network outputs (`a`) against ground-truth targets (`t`) for each output
        layer with an attached `DNN.TRG`.

        Grid Layout:
          - Rows: Output layers with `DNN.TRG` (1 row per target layer; multi-neuron
            outputs `neuronN > 1` are flattened across all neurons and samples).
          - Columns: Active data splits (`train`, `test` [opt], `valid` [opt], `full` [opt]).

        Subplot Elements:
          - Scatter circles (`out`): Individual `(t, a)` target-vs-output data points.
          - Dashed diagonal (`a = t`): Ideal 1:1 line representing perfect prediction.
          - Solid colored line (`fit`): Ordinary least-squares linear fit
            `a = k*t + b` (displayed along the right border of each subplot).
          - `R` value (bottom center): Pearson correlation coefficient between `t` and `a`
            (`R = 1.0` indicates a perfect positive linear match; `NaN` if constant).

        """

        for inp in self._inputs:
            if inp._Q == 0:
                DNN._raiseException(
                    f"[ DNN.regressionGraph ]: 'DNN.IN' with id:'{inp._id}' "
                    "is not initialized or set (with DNN.updIN) "
                    "[ hint: revise your code ]"
                )

        regrIt = []

        for lay in self._layers:
            if lay._isOut:
                if lay._target is None:
                    continue

                outTrg = []
                self.sim("train", prnt='')
                outTrg.append(
                    [lay._a.copy(), lay._extSimTrg.copy()
                     if lay._extSimTrg is not None else lay._target._trg.copy()]
                )

                if self._testRng is not None and len(self._testRng) > 0:
                    self.sim("test", prnt='')
                    outTrg.append(
                        [lay._a.copy(), lay._extSimTrg.copy()]
                    )
                if self._validRng is not None and len(self._validRng) > 0:
                    self.sim("valid", prnt='')
                    outTrg.append(
                        [lay._a.copy(), lay._extSimTrg.copy()]
                    )

                if len(outTrg) > 1:
                    self.sim(None, prnt='')  # full
                    outTrg.append(
                        [lay._a.copy(), lay._extSimTrg.copy()
                         if lay._extSimTrg is not None else lay._target._trg.copy()]
                    )

                regrIt.append(RegrGraphIt(outTrg,
                                          layTxt=f"'{lay._id}' [{lay._idx+1}]"))

        if len(regrIt) == 0:
            DNN._raiseException(
                "[ DNN.regressionGraph ]: no output layer with 'DNN.TRG' was found "
                "[ hint: set 'target=DNN.TRG(...)' or call 'DNN.updTRG' ]"
            )

        regressGraph(regrIt, winTxt='DNN: Regression Graph')

    def confusionGraph(self, classNames: list[str] | None = None):
        """
        Show MATLAB-style Confusion Matrix across train / test / valid / full splits.

        Supports single- and multi-input / multi-target networks automatically:
        simulates all inputs and plots confusion matrices for every output layer
        with an attached `DNN.TRG`.

        `classNames` -> optional list mapping integer class indices (`0 .. C-1`)
                        to readable class labels. If `None`, raw integer indices
                        are displayed. (Note: in multi-target networks, all target
                        layers share the same `classNames` list).

        Matrix Layout (MATLAB `plotconfusion` style):
          - Rows (`Output Class`): Predicted class (`0 .. C-1`)
          - Columns (`Target Class`): Ground-truth target class (`0 .. C-1`)
          - Diagonal cells (green): Correct predictions (`count` and `% of total Q`)
          - Off-diagonal cells (red): Misclassifications (`count` and `% of total Q`)
          - Right summary column (`Σ`): Precision (`% correct` / `% error` per predicted class)
          - Bottom summary row (`Σ`): Recall (`% correct` / `% error` per target class)
          - Bottom-right cell: Overall accuracy (`%`) and error rate (`%`)
        """
        confIt = []
        for lay in self._layers:
            if lay._isOut and lay._target is not None:
                splits = [('train', 'train')]
                if self._testRng is not None and len(self._testRng) > 0:
                    splits.append(('test', 'test'))
                if self._validRng is not None and len(self._validRng) > 0:
                    splits.append(('valid', 'valid'))
                if len(splits) > 1:
                    splits.append((None, 'full'))

                for sim_arg, label in splits:
                    self.sim(sim_arg, prnt='')
                    trg = lay._extSimTrg if lay._extSimTrg is not None else lay._target._trg
                    confIt.append(ConfGraphIt(
                        trg=trg.copy(),
                        out=lay._a.copy(),
                        layTxt=f"'{lay._id}' [{label}]",
                        classNames=classNames
                    ))

        if len(confIt) == 0:
            DNN._raiseException(
                "[ DNN.confusionGraph ]: no output layer with 'DNN.TRG' was found")

        confusionGraph(confIt, winTxt='DNN: Confusion Matrix')

    def patternGraph(self, inp: str = 'full',
                     imgShape: tuple[int, int] | None = None,
                     classNames: list[str] | None = None,
                     maxSamples: int = 25,
                     onlyErrors: bool = False,
                     map: list[str] | None = None):
        """
        Visualizes sample inputs alongside predicted vs target classes.

        `inp` -> Dataset split to simulate and plot (e.g., `'test'`, `'train'`,
                `'valid'`, or `'full'` for the entire dataset). Defaults to `'full'`.
        `imgShape=(sqrt(R), sqrt(R))` -> renders 2D grayscale bitmaps (e.g. `(8, 8)`
          for UCI Digits with `R=64`), or any `(H, W)` tuple where `H * W == R`.
          if `imgShape=None` renders 1D feature bar profiles: each vertical bar 
            shows the normalized magnitude (y-axis) of an input feature ordered
            from index 0 to R-1. (e.g. UCI Letters)
        `classNames` -> optional list mapping integer class indices to readable labels.
                If `None`, raw integer indices are displayed.
        `maxSamples` -> maximum number of sample subplots to display in the grid.
                Defaults to `25`.
        `onlyErrors` -> if `True`, filters the plot to show only misclassified samples
            (`P != T`). Defaults to `False`.
        `map` -> optional `['in-id', 'out-lay-id']` list of size 2 specifying
            which input and output target layer to plot in multi-input / multi-target 
            networks. If `None`, defaults to the first input (`self._inputs[0]`) 
            and the first output layer with `DNN.TRG`.

        Subplot Title Format:
        `P:<pred> (<conf>%) | T:<target>`
         `P`: Predicted class label
         `<conf>%`: Model confidence (max output probability as a percentage)
         `T`: Target (ground-truth) class label
         Color: Green if prediction matches target (`P == T`), red otherwise
        """

        if len(self._inputs) == 0:
            DNN._raiseException("[ DNN.patternGraph ]: no 'DNN.IN' was found")

        in_obj = None
        out_lay = None

        if map is not None:
            if not isinstance(map, (list, tuple)) or len(map) != 2 or \
                    not all(isinstance(x, str) for x in map):
                DNN._raiseException(
                    "[ DNN.patternGraph ]: bad argument 'map' "
                    "[ hint: expected ['in-id', 'out-lay-id'] of size 2 ]"
                )

            in_id, out_id = map[0].strip(), map[1].strip()

            in_obj = next((x for x in self._inputs if x._id == in_id), None)
            if in_obj is None:
                DNN._raiseException(
                    f"[ DNN.patternGraph ]: bad input id '{in_id}' in 'map' "
                    "[ hint: check match with those in 'DNN.IN'(s) ]"
                )

            out_lay = next((l for l in self._layers if l._id == out_id), None)
            if out_lay is None:
                DNN._raiseException(
                    f"[ DNN.patternGraph ]: bad layer id '{out_id}' in 'map' "
                    "[ hint: check match with those in 'DNN.LAY'(s) ]"
                )
            if not out_lay._isOut or out_lay._target is None:
                DNN._raiseException(
                    f"[ DNN.patternGraph ]: layer '{out_id}' in 'map' is not an output "
                    "layer with 'DNN.TRG' [ hint: set 'target=DNN.TRG(...)' or call 'DNN.updTRG' ]"
                )
        else:
            in_obj = self._inputs[0]
            out_lay = next((l for l in self._layers if l._isOut and l._target is not None),
                           None)
            if out_lay is None:
                DNN._raiseException(
                    "[ DNN.patternGraph ]: no output layer with 'DNN.TRG' was found "
                    "[ hint: set 'target=DNN.TRG(...)' or call 'DNN.updTRG' ]"
                )

        if imgShape is not None:
            if (not isinstance(imgShape, (tuple, list)) or len(imgShape) != 2 or
                    not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in imgShape) or
                    imgShape[0] * imgShape[1] != in_obj._R):
                DNN._raiseException(
                    f"[ DNN.patternGraph ]: bad 'imgShape' {imgShape} for input "
                    f"'{in_obj._id}' (R={in_obj._R}) "
                    "[ hint: expected (H, W) tuple where H * W == R ]"
                )

        try:
            self.sim(inp if inp != 'full' else None, prnt='')
        except DNNError as exc:
            raise DNNError(f"{Col.FGRED}[ DNN.patternGraph ] {exc}{Col.ENDC}") \
                from exc

        in_arr = in_obj._extSimInp if in_obj._extSimInp is not None \
            else in_obj._inp
        trg = out_lay._extSimTrg if out_lay._extSimTrg is not None \
            else out_lay._target._trg

        map_txt = f" ({in_obj._id}->{out_lay._id})" \
            if (map is not None or len(self._inputs) > 1 or
                sum(1 for l in self._layers if l._isOut and l._target is not None) > 1) else ""

        patternGraph(
            inp=in_arr,
            trg=trg,
            out=out_lay._a,
            imgShape=imgShape,
            classNames=classNames,
            maxSamples=maxSamples,
            onlyErrors=onlyErrors,
            winTxt=f"DNN: Pattern Recognition [ '{inp}' ]{map_txt}"
        )

    def updIN(self, inps: list[list] | list[ndarray] | ndarray, ids: str = ''):
        """
        Update inputs `IN`

        `inps` -> [ IN[ ['inp'ut, .. `R`], [ ... ], ... `Q` ] , IN[ ... ] ... `N`] \n
                  (or a single `ndarray` for a single-input network when `ids` == `''`) \n
        `ids`  -> 'id' or 'id1,id2,...' or `''` (`inps` in order)  \n

         Note: if `ids` != `''`, then the count of `inps` must match the count of `ids`
        """

        def getInp(id):

            for inp in self._inputs:
                if inp._id == id:
                    return inp
            DNN._raiseException(f"[ DNN.updIN ]: bad 'id' in 'ids': '{id}' "
                                "[ hint: check match with those in 'DNN.IN'(s) ]")

        if not isinstance(ids, str):
            DNN._raiseException("[ DNN.updIN ]: bad argument 'ids' "
                                "[ hint: must be <str> ]")

        if ids == '' and len(self._inputs) == 1 and isinstance(inps, ndarray):
            inps = [inps]

        if not isinstance(inps, list) or len(inps) == 0:
            DNN._raiseException("[ DNN.updIN ]: bad argument 'inps' "
                                "[ hint: must be a non-empty <list> "
                                "(or <ndarray> for single input) ]")

        if len(inps) > len(self._inputs):
            DNN._raiseException("[ DNN.updIN ]: the count of 'inps' exceeds "
                                "the count of 'DNN.IN'(s) "
                                "[ hint: see 'DNN.IN' connection count ]")

        self._Q = None

        if ids == '':

            for inp, data in zip(self._inputs, inps):
                inp._updIN(self, data)
        else:

            spl = [x.strip() for x in ids.split(',')]
            if len(spl) != len(inps):
                DNN._raiseException("[ DNN.updIN ]: the count of 'ids' is not equal "
                                    "to the count of 'inps' "
                                    "[ hint: see header ]")

            if len(set(spl)) != len(spl):
                DNN._raiseException("[ DNN.updIN ]: duplicate 'id' found in 'ids' "
                                    "[ hint: each input id must be unique ]")

            for inp_id, data in zip(spl, inps):
                inp = getInp(inp_id)
                inp._updIN(self, data)

            # Re-verify untouched inputs
            for inp in self._inputs:
                if inp._Q > 0 and inp._Q != self._Q:
                    DNN._raiseException(f"[ DNN.IN '{inp._id}' ]: inconsistent 'Q' ({inp._Q}) "
                                        f"with updated 'Q' ({self._Q}) "
                                        "[ hint: update all 'DNN.IN'(s) with matching "
                                        "sample size ]")
        for lay in self._layers:
            lay._updIN()

        self.__dataDiv()

    def updTRG(self, trgs: list | ndarray, layIds: str = ''):
        """
        Update targets `TRG`

        `trgs` -> [ TRG[ [target, .. `neuronN`], [ ... ], ... `Q` ] , TRG[ ... ] ... `N` ] \n
        `layIds` -> 'id' or 'id1,id2,...' or `''` (`trgs` mapped to output layers in order) \n
            (or a single `ndarray` for a single-target network when `layIds` == `''`) \n
         Note: if `layIds` != `''`, then `trgs`-`N` must match with `layIds`-count
         Note: `TRG` vectors lengths and sample size should be equal to
              the number of neurons `neuronN` in the target layer and sample
               size `Q` of the `DNN.IN`(s)
         Note: `DNN.IN`(s) must be set before using `updTRG`
        """

        outLayers = [lay for lay in self._layers if lay._isOut]

        def getLay(id):

            for lay in outLayers:
                if lay._id == id:
                    return lay
            DNN._raiseException(f"[ DNN.updTRG ]: bad 'id' in 'layIds': '{id}' "
                                "[ hint: check match with those in 'DNN.LAY'(s) ]")

        if not isinstance(layIds, str):
            DNN._raiseException("[ DNN.updTRG ]: bad argument 'layIds' "
                                "[ hint: must be <str> ]")

        if layIds == '' and len(outLayers) == 1 and isinstance(trgs, ndarray):
            trgs = [trgs]

        if not isinstance(trgs, list) or len(trgs) == 0:
            DNN._raiseException("[ DNN.updTRG ]: bad argument 'trgs' "
                                "[ hint: must be a non-empty <list> (or <ndarray> for single output) ]")

        if len(trgs) > len(outLayers):
            DNN._raiseException("[ DNN.updTRG ]: the count of 'trgs' exceeds "
                                "the count of output layers "
                                "[ hint: check output 'DNN.LAY' count ]")

        if layIds == '':

            for lay, data in zip(outLayers, trgs):
                lay._updTRG(self, data)
        else:

            spl = [x.strip() for x in layIds.split(',')]
            if len(spl) != len(trgs):
                DNN._raiseException("[ DNN.updTRG ]: the count of 'layIds' is not equal "
                                    "to the count of 'trgs' "
                                    "[ hint: see header ]")

            if len(set(spl)) != len(spl):
                DNN._raiseException("[ DNN.updTRG ]: duplicate 'id' found in 'layIds' "
                                    "[ hint: each layer id must be unique ]")

            for lay_id, data in zip(spl, trgs):
                lay = getLay(lay_id)
                lay._updTRG(self, data)

    def updLW(self,
              W: float | ndarray | list | None = None,
              dst: str = ''
              ):
        """
        Update of `L`ayer(s) `W`eights

        `W` -> weights: [ outN x ( delN * inN ) ] (*) \n
             `<float | int>`  -> all the same (=`W`) \n
             `<ndarray>` -> must match the `W`-structure(*) \n
             `<list>`    -> must match the `W`-structure(*) \n
             `<None>`    -> set random (default) \n

        `dst` -> destination: 'layer-id[:connection-id]' (ex: 'lay1:in1' or 'lay1') \n
          `''`         -> update all weights (works only with `W`: `<float | int | None>`) \n
          `'layer-id'` -> update all connections of layer (works only with `W`: `<float | int | None>`)

        """

        def badArg(v):

            DNN._raiseException(f"[ DNN.updLW ]: bad argument '{v}' "
                                "[ hint: see header ]")

        def getLay(layId):

            for lay in self._layers:
                if lay._id == layId:
                    return lay
            DNN._raiseException(f"[ DNN.updLW ]: bad layer id: '{layId}' "
                                "[ hint: check match with those in 'DNN.LAY'(s) ]")

        def getIW(layId, cnnId):

            lay = getLay(layId)
            for cnn in lay._cnn:
                if cnn._id == cnnId:
                    return cnn
            DNN._raiseException(f"[ DNN.updLW ]: bad layer connection id: '{cnnId}' "
                                "[ hint: check match with those in 'DNN.(IW/LW)'(s) ]")

        def isScalarOrNone(v):
            return (isinstance(v, (float, int)) and
                    not isinstance(v, bool)) or v is None

        if not isinstance(dst, str):
            badArg('dst')

        if dst == '':
            if isScalarOrNone(W):
                for lay in self._layers:
                    lay._updLW(W)
            else:
                badArg('W')
        else:
            spl = [x.strip() for x in dst.split(':')]
            l = len(spl)
            if l == 1:
                if not isScalarOrNone(W):
                    badArg('W')
                lay = getLay(spl[0])
                lay._updLW(W)
            elif l == 2:
                lw = getIW(spl[0], spl[1])
                lw._updLW(W)
            else:
                badArg('dst')

    def updB(self,
             b: float | int | ndarray | list | str | None = None,
             dst: str = ''):
        """
        Update `B`ias(es)

        `b` -> bias:
          `<float | int>` -> all the same (=`b`) \n
          `<ndarray>`     -> must be (neuronN x 1) or (1 x neuronN) \n
          `<list>`        -> must be a 1D list, ex: [ 1, 2, ..., neuronN ] \n
          `<str>`         -> 'no' or '-' means no bias \n
          `<None>`        -> set random \n
        `dst`  -> destination: 'layer-id' (ex: 'lay1')
          `''` -> update all biases ( works only with: `b: <float | int | str | None>` )
        """

        def badArg(v):

            DNN._raiseException(f"[ DNN.updB ]: bad argument '{v}' "
                                "[ hint: see header ]")

        def getLay(layId):

            for lay in self._layers:
                if lay._id == layId:
                    return lay
            DNN._raiseException(f"[ DNN.updB ]: bad layer id: '{layId}' "
                                "[ hint: check match with those in 'DNN.LAY'(s) ]")

        def isScalarStrOrNone(v):
            return (isinstance(v, (float, int)) and not isinstance(v, bool)) \
                or (isinstance(v, str) and (v == 'no' or v == '-')) \
                or v is None

        if not isinstance(dst, str):
            badArg('dst')

        if dst == '':
            if isScalarStrOrNone(b):
                for lay in self._layers:
                    lay._updB(b)
            else:
                badArg('b')
        else:
            if not (isScalarStrOrNone(b) or isinstance(b, (ndarray, list))):
                badArg('b')
            lay = getLay(dst.strip())
            lay._updB(b)

    def randomizeWb(self):
        """
        Randomize weights and biases
        """

        for lay in self._layers:
            if not lay._noBias:
                fillRand(lay._b)
            for cnn in lay._cnn:
                if cnn._W is not None:
                    fillRand(cnn._W)

    def print(self,
              arg: str | int | list = 'short',
              target: str = 'LAY'):
        """
        `Print info about 'DNN' network`

        `arg`:
         `<str>`  'short' short info of 'LAY' (only) \n
         `<str>`  'more'  verbose info of 'LAY (only)' \n
         `<int>`  direct 'LAY/IN' info  1...M (or 1...I for 'IN') \n
         `<list>` [ 1, 3, ... M ] info of selected 'LAY/IN' \n
        `target` -> 'LAY'(layer) or 'IN'(inputs) or 'INTRG'(inputs+targets) \n
        """

        def badArg(v='arg'):
            DNN._raiseException(f"[ DNN.print ]: bad argument '{v}' "
                                "[ hint: see header ]")

        def bias(i):
            print()
            if not self._layers[i]._noBias:
                npToStr(self._layers[i]._b,
                        f"bias:{getDim(self._layers[i]._b,True)}  ",
                        round=4,
                        printOut=True)
            else:
                print("bias: [] (not set)")

        def printRng(arr, head):
            if arr is None:
                print(f"{head}None")
            else:
                npToStr(arr.reshape(1, -1), head, printOut=True)

        def prntTrg(arg, lay=None):

            def prnt(arg, lay):
                if lay._target is not None:
                    if arg == 'more':
                        print(f"\n[ TRG: R:{lay._target._R} "
                              f"Q:{lay._target._Q} ] [...]")
                    else:
                        lay._target._print()
                elif lay._isOut:
                    if arg == 'more':
                        print(f"\n[ TRG: R:0 Q:0 ] [] (not set)")
                    else:
                        print(
                            f"\n--- [ TRG: R:0 Q:0 LAY:'{lay._id}' ] [] (not set)")

            if lay is not None:
                prnt(arg, lay)
            else:
                for _lay in self._layers:
                    prnt(arg, _lay)

        if target == 'LAY':
            arr = self._layers
            IM = self._M
            print(f"\n--- --- --- --- [ DNN [ '{target}' '{arg}' ] ]")
        elif target == 'IN' or target == 'INTRG':
            arr = self._inputs
            IM = self._I
            print(f"\n--- --- --- --- [ DNN [ '{target}' "
                  f"Q:{self._Q} ] ]")
            print()
            printRng(None if self.__dataDivRat is None else
                     np.array(self.__dataDivRat), "ratios: ")
            printRng(self._trainRng, "train:  ")
            printRng(self._testRng, "test:   ")
            printRng(self._validRng, "valid:  ")
        else:
            badArg('target')

        if isinstance(arg, str):
            if arg == 'short' and target == 'LAY':
                print()
                s = self.shortNetRepr(cnnDiv="\n    ")
                print(f'{s}')
            elif arg == 'more' or (arg == 'short'
                                   and (target == 'IN' or target == 'INTRG')):
                i = 0
                while i < IM:
                    arr[i]._print(i, "--- ")
                    if target == 'LAY':
                        prntTrg(arg, arr[i])
                        bias(i)
                    i += 1
                if target == 'INTRG':
                    prntTrg(arg)
            else:
                badArg("arg")
        elif isinstance(arg, list):
            prefx = ""
            l = len(arg)
            if l == 0:
                badArg()
            if target == 'INTRG':
                badArg('trg')
            elif l > 1:
                prefx = "--- "
            i = 0
            while (i < l):
                idx = arg[i]
                if isinstance(idx, int) and not isinstance(idx, bool) \
                        and idx > 0 and idx <= IM:
                    idx -= 1
                    arr[idx]._print(idx, prefx)
                    if target == 'LAY':
                        prntTrg('more', arr[idx])
                        bias(idx)
                else:
                    badArg()
                i += 1
        elif isinstance(arg, int) and not isinstance(arg, bool) \
                and arg > 0 and arg <= IM:
            if target == 'INTRG':
                badArg('trg')
            arg -= 1
            arr[arg]._print(arg)
            if target == 'LAY':
                prntTrg('more', arr[arg])
                bias(arg)
        else:
            badArg()

        print("\n--- --- --- ---")

    def shortNetRepr(self, prnt: bool = False,
                     div: str = "\n",
                     cnnDiv: str = " ",
                     lEdge: str = "[ ",
                     rEdge: str = " ]"
                     ) -> str:
        """
        Return (and optionally print) a short string representation of 
        the `DNN` network
        """
        out: str = ""

        def cnn(m):

            def delay(cnn):
                out = ""
                if cnn._delN > 0:
                    out += " d:"
                    if not cnn._hasDel:
                        out += "0"
                    else:
                        out += f"{cnn._delay}"
                return out

            out = ""
            lay = self._layers[m]
            cnn = lay._cnn
            C = len(cnn)
            c = 0
            while c < C:
                if c == 0:
                    out += "( "
                if isinstance(cnn[c]._cnnRef, DNN.IN):
                    out += f"[ IW:'{cnn[c]._id}' R:{cnn[c]._cnnRef._R} "
                    out += f"Q:{cnn[c]._cnnRef._Q} "
                    if cnn[c]._W is not None:
                        out += f"m:{cnn[c]._W.shape[0]}x{cnn[c]._W.shape[1]}"
                    else:
                        out += f"m:0x0"
                    out += delay(cnn[c])
                else:
                    out += f"[ LW:'{cnn[c]._id}'"
                    out += f" m:{cnn[c]._outN}x{cnn[c]._inDN}"
                    out += delay(cnn[c])
                if c == C-1:
                    # if m == self._M-1:
                    if lay._target is not None:
                        out += f" ]{cnnDiv}[ TRG: R:{lay._target._R} "\
                            f"Q:{lay._target._Q} [...]"
                    out += " ] ) -> "
                else:
                    out += f" ]{cnnDiv}"
                c += 1
            return out

        m = 0
        while (m < self._M):
            out += lEdge
            out += cnn(m)
            lay = self._layers[m]
            b = "no" if lay._noBias else f"{lay._neuronN}x1"
            out += f"LAY:'{lay._id}'" \
                f" n:{lay._neuronN}" \
                f" b:{b}" \
                f" f:'{lay._tf()}'" \
                f"{' out' if lay._isOut else '' }"
            if m < self._M-1:
                out += f"{rEdge}{div}"
            else:
                out += rEdge
            m += 1
        if prnt:
            print(out)
        return out

    def view(self, mathRep=True, startScale=1):
        """
        View Graph Network Representation
        """

        GNR(self, mathRep, startScale)

    def save(self, fname: str):
        """
        Save `DNN` to file

        `fname` -> file name
        """

        if not isinstance(fname, str) or fname == '':
            DNN._raiseException("[ DNN.save ]: bad argument for 'fname'")

        line = io.StringIO()

        # ----------------------- inputs:
        line.write('[')
        l = len(self._inputs)-1
        for inp in self._inputs:
            line.write(inp._id)
            if inp._idx < l:
                line.write(',')
        line.write(']\n')

        # ----------------------- data-div
        line.write('-' if self.__dataDivRat is None else str(self.__dataDivRat))
        line.write('\n')

        # ----------------------- layers:
        line.write('[')
        l = len(self._layers)-1
        for lay in self._layers:
            line.write('[')
            line.write(lay._id)
            ll = len(lay._cnn)
            if ll > 0:
                ll -= 1
                line.write(',')
                for idx, cnn in enumerate(lay._cnn):
                    line.write(cnn._id)
                    if idx < ll:
                        line.write(',')
            line.write(']')
            if lay._idx < l:
                line.write(',')
        line.write(']\n')

        # layer:
        # [neurons,func,isOut]
        # b64:bias
        # connection:
        #   [ delay data ]
        #   b64:delay
        #   b64:W

        for lay in self._layers:

            # --- neurons
            line.write('[')
            line.write(str(lay._neuronN))
            line.write(',')
            line.write(lay._tf())
            line.write(',')
            line.write('1' if lay._isOut else '0')
            line.write(']\n')

            # --- bias
            if lay._noBias:
                line.write('-')
            else:
                line.write(f'{lay._b.shape[0]}x{lay._b.shape[1]}'+' ')
                s = npToStr64(lay._b)
                line.write(str(len(s))+' ')
                line.write(s)
            line.write('\n')

            # --- connections:
            for idx, cnn in enumerate(lay._cnn):
                # delay
                if cnn._hasDel:
                    line.write(str(cnn._delay))
                else:
                    line.write('0')
                line.write('\n')
                # W
                if cnn._W is not None:
                    line.write(f'{cnn._W.shape[0]}x{cnn._W.shape[1]}'+' ')
                    s = npToStr64(cnn._W)
                    line.write(str(len(s))+' ')
                    line.write(s)
                else:
                    line.write('-')
                line.write('\n')

        # split ranges (optional)
        if self.__dataDivRat is not None and len(self.__dataDivRat) > 1:
            for rng in (self._trainRng, self._testRng, self._validRng):
                if rng is None:
                    line.write('-\n')
                else:
                    line.write('[' + ','.join(str(int(x))
                               for x in rng) + ']\n')

        try:
            with open(fname, "w", encoding="utf-8") as f:
                f.write(line.getvalue())
        except Exception as e:
            DNN._raiseException(f"[ DNN.save ]: an error occurred: {e}")

    def clone(self) -> 'DNN':
        """
        Clone current `DNN`

        """

        inputs: list[DNN.IN] = []
        layers: list[DNN.LAY] = []

        for inp in self._inputs:
            inputs.append(DNN.IN(inp._id, np.copy(inp._inp)))

        for lay in self._layers:

            cnn: list[DNN.LW] = []

            for _cnn in lay._cnn:
                cnn.append(DNN.LW(_cnn._id,
                                  delay=list(_cnn._delay),
                                  W=None if _cnn._W is None else np.copy(
                                      _cnn._W)
                                  ))
            layers.append(
                DNN.LAY(lay._id,
                        cnn,
                        b='-' if lay._noBias else np.copy(lay._b),
                        neuronN=lay._neuronN,
                        isOut=lay._isOut,
                        target=None if lay._target is None else DNN.TRG(
                            np.copy(lay._target._trg)),
                        tf=lay._tf
                        )
            )
        dnn = DNN(inputs, layers,
                  dataDivRat=None if self.__dataDivRat is None
                  else list(self.__dataDivRat))
        # need to be overwritten to preserve ranges
        dnn._trainRng = None if self._trainRng is None else \
            np.copy(self._trainRng)
        dnn._testRng = None if self._testRng is None else \
            np.copy(self._testRng)
        dnn._validRng = None if self._validRng is None else \
            np.copy(self._validRng)
        dnn._updNe()

        return dnn

    # static public:

    @staticmethod
    def load(fname: str,
             inps: list | ndarray = None,
             trg: list | ndarray = None) -> 'DNN':
        """
        Load `DNN` from file

        `fname` -> file name \n
        `inps`  -> see `DNN.updIN` \n
        `trg`   -> see `DNN.updTRG` \n

        Notes:
         You should use the same `inp` dimension `R` as
          before saving, otherwise W-matrix will be lost (reinitialized)
        """

        if not isinstance(fname, str) or fname == '':
            DNN._raiseException("[ DNN.load ]: bad argument for "
                                f"'fname'")

        content = ''
        pos = 0

        try:
            with open(fname, 'r', encoding='utf-8') as file:
                content = file.read()
        except FileNotFoundError:
            DNN._raiseException(
                f"[ DNN.load ]: the file '{fname}' was not found")
        except Exception as e:
            DNN._raiseException(f"[ DNN.load ]: an error occurred: {e}")

        def readLine() -> str:
            nonlocal pos
            line = ''
            while pos < len(content):
                c = content[pos]
                if (c == '\n'):
                    break
                else:
                    line += c
                pos += 1
            pos += 1
            return line

        def readNpLine() -> str:
            nonlocal pos
            line = ''
            shape = ''
            # read shape
            while pos < len(content):
                c = content[pos]
                if c != ' ':
                    shape += c
                else:
                    break
                pos += 1
            spl = shape.split('x')
            shape = (int(spl[0]), int(spl[1]))
            pos += 1
            # read size
            while pos < len(content):
                c = content[pos]
                if c != ' ':
                    line += c
                else:
                    break
                pos += 1
            pos += 1
            l = int(line)
            line = ''
            # read np
            l = pos+l
            while pos < l:
                line += content[pos]
                pos += 1
            pos += 1
            return line, shape

        def mapToInt(s):
            return int(s)

        def mapToFloat(s):
            return float(s)

        inputs: list[DNN.IN] = []
        layers: list[DNN.LAY] = []
        _dataDiv = None

        try:

            # --- inputs
            line = readLine()
            _inps = arrStrRepToList(line)
            for id in _inps:
                inputs.append(DNN.IN(id))

            # --- data-div
            line = readLine()
            _dataDiv = None if line == '-' else arrStrRepToList(
                line, mapToFloat)

            # --- layers
            line = readLine()
            _layers = arrStrRepToList(line)
            lay_tot = len(_layers)
            i = 0

            while i < lay_tot:

                cnn: list[DNN.LW] = []
                l = len(_layers[i])

                if l > 0:

                    # lay-data
                    line = readLine()
                    _lay = arrStrRepToList(line)
                    n = int(_lay[0])  # neurons

                    # bias
                    if content[pos] != '-':
                        line, shape = readNpLine()
                        _b = npFromStr64(line, DNN.M_DTYPE, shape)
                    else:
                        _b = '-'
                        pos += 2

                    layId = _layers[i][0]
                    ii = 1

                    while ii < l:
                        id = _layers[i][ii]
                        line = readLine()
                        # delay
                        _del = 0 if line == '0' else \
                            arrStrRepToList(line, mapToInt)
                        if content[pos] != '-':
                            line, shape = readNpLine()
                            _W = npFromStr64(line, DNN.M_DTYPE, shape)
                        else:
                            _W = None
                            pos += 2
                        # im/lw
                        cnn.append(DNN.LW(id, delay=_del, W=_W))
                        ii += 1

                    layers.append(
                        DNN.LAY(layId,
                                cnn,
                                b=_b,
                                neuronN=int(n),
                                isOut=True if _lay[2] == '1' else False,
                                tf=TF.resTF(_lay[1])
                                )
                    )
                i += 1

        except Exception as e:
            DNN._raiseException(
                f"[ DNN.load ]: a parsing error occurred ( {e} )")

        dnn = DNN(inputs, layers, dataDivRat=_dataDiv)

        # --- optional split ranges
        saved_ranges = []
        while pos < len(content):
            rng_line = readLine()
            if rng_line != '':
                saved_ranges.append(rng_line)

        if trg is not None and inps is None:
            DNN._raiseException(
                "[ DNN.load ]: 'trg' cannot be set when 'inps' is None "
                "[ hint: pass 'inps' together with 'trg', or call 'updIN' "
                "before 'updTRG' ]")

        if inps is not None:
            dnn.updIN(inps)

            if len(saved_ranges) == 3 and _dataDiv is not None \
                    and len(_dataDiv) > 1:
                try:
                    r_train = None if saved_ranges[0] == '-' else np.array(
                        arrStrRepToList(saved_ranges[0], mapToInt), dtype=int)
                    r_test = None if saved_ranges[1] == '-' else np.array(
                        arrStrRepToList(saved_ranges[1], mapToInt), dtype=int)
                    r_valid = None if saved_ranges[2] == '-' else np.array(
                        arrStrRepToList(saved_ranges[2], mapToInt), dtype=int)
                except Exception as e:
                    DNN._raiseException(
                        "[ DNN.load ]: a parsing error occurred in "
                        f"split ranges ( {e} )")

                tot_len = (
                    (0 if r_train is None else len(r_train)) +
                    (0 if r_test is None else len(r_test)) +
                    (0 if r_valid is None else len(r_valid))
                )
                if tot_len == dnn._Q:
                    dnn._trainRng = r_train
                    dnn._testRng = r_test
                    dnn._validRng = r_valid
                    dnn._updNe()

        if trg is not None:
            dnn.updTRG(trg)

        return dnn

    @staticmethod
    def MATLAB(fname: str,
               inps: list | ndarray = None,
               trg: list | ndarray = None
               ) -> 'DNN':
        """
        Synchronizing Matlab `NN` with Python `DNN`
        [ tested only with MATLAB R2017b ]

        `inps` -> see `DNN.updIN` \n
        `trg`  -> see `DNN.updTRG`
        """

        if not isinstance(fname, str) or fname == '':
            DNN._raiseException("[ DNN.MATLAB ]: bad argument for 'fname'")

        try:
            with open(fname, 'r') as file:
                content = file.read()
        except FileNotFoundError:
            DNN._raiseException(
                f"[ DNN.MATLAB ]: the file '{fname}' was not found")
        except Exception as e:
            DNN._raiseException(f"[ DNN.MATLAB ]: an error occurred: {e}")

        def strToArr(s, dtype=[np.int32],
                     ii=0, deep=0) -> tuple[ndarray, int, int]:
            """
             - tested with 1-depth only [ [] ]
             - no parsing error check, just for local use
            """

            def getShape(i, lvl=0):
                r = 1
                c = 1
                stk = -1
                while i < len(s):
                    if s[i] == '[':
                        stk += 1
                    elif s[i] == ']':
                        stk -= 1
                        if stk == -1:
                            return (r, c)
                    else:
                        if stk == lvl:
                            if s[i] == ',':
                                c += 1
                            elif s[i] == ';':
                                c = 1
                                r += 1
                    i += 1
                raise ValueError("unclosed bracket in MATLAB export")

            _dtype = dtype[deep]
            r, c = getShape(ii, 0)
            arr: ndarray = np.zeros((r, c), dtype=_dtype)
            stk = -1
            i = 0
            j = 0
            _s = ''
            while ii < len(s):
                if s[ii] == '[':
                    stk += 1
                    if stk > 0:
                        deep += 1
                        _arr, ii, deep = strToArr(s, dtype, ii, deep)
                        arr[i, j] = _arr
                        stk -= 1
                elif s[ii] == ']':
                    stk -= 1
                    if stk == -1 and _s != '':
                        arr[i, j] = np.array(_s).astype(_dtype)
                    if stk == -1:
                        deep -= 1
                        return (arr, ii, deep)
                else:
                    if s[ii] == ',':
                        if _s != '':
                            arr[i, j] = np.array(_s).astype(_dtype)
                        _s = ''
                        j += 1
                    elif s[ii] == ';':
                        if _s != '':
                            arr[i, j] = np.array(_s).astype(_dtype)
                        _s = ''
                        j = 0
                        i += 1
                    else:
                        _s += s[ii]
                ii += 1

            return (arr, ii)

        def isTrue(idx: ndarray) -> bool:
            """
            true: 1,2,3... > 0 and not [] (empty array parsed as [[0]])
            """
            if isinstance(idx, ndarray):
                if idx.size == 0:
                    return False
                if idx.dtype == 'object':
                    return int(idx) > 0
                if idx.size == 1:
                    return idx.item() > 0
                return True
            else:
                return int(idx) > 0

        # --- get data

        try:
            lines = content.split('\n')
            short = strToArr(lines[0])[0]
            b_cnn = strToArr(lines[1])[0]
            inp_cnn = strToArr(lines[2])[0]
            lay_cnn = strToArr(lines[3])[0]
            out_cnn = strToArr(lines[4])[0]
            inp = strToArr(lines[5])[0]
            lay = strToArr(lines[6], [object])[0]
            inpDel = strToArr(lines[7], [object, np.int32])[0]
            layDel = strToArr(lines[8], [object, np.int32])[0]
            IW = strToArr(lines[9], [object, DNN.M_DTYPE])[0]
            LW = strToArr(lines[10], [object, DNN.M_DTYPE])[0]
            B = strToArr(lines[11], [object, DNN.M_DTYPE])[0]
            div_arr = strToArr(lines[12], [DNN.M_DTYPE])[0]
            train_ind = strToArr(lines[13], [np.int32])[0]
            test_ind = strToArr(lines[14], [np.int32])[0]
            val_ind = strToArr(lines[15], [np.int32])[0]
        except Exception as e:
            DNN._raiseException(
                f"[ DNN.MATLAB ]: a parsing error occurred ( {e} )")

        dataDivRat = div_arr.flatten().tolist() if isTrue(div_arr) else None

        # --- build

        inp_tot = short[0, 0]
        lay_tot = short[0, 1]

        inputs: list[DNN.IN] = []
        i = 0
        while i < inp_tot:
            inputs.append(
                DNN.IN(f'in{i+1}')
            )
            i += 1

        layers: list[DNN.LAY] = []
        i = 0
        while i < lay_tot:

            cnn: list[DNN.LW] = []

            # iw
            l = len(inp_cnn[i])
            j = 0
            while j < l:
                if isTrue(inp_cnn[i, j]):
                    cnn.append(
                        DNN.LW(f'in{j+1}',
                               delay=list(inpDel[i, j][0])
                               if isTrue(inpDel[i, j])
                               else [0],
                               W=IW[i, j])
                    )
                j += 1

            # lw
            l = len(lay_cnn[i])
            j = 0
            while j < l:
                if isTrue(lay_cnn[i, j]):
                    cnn.append(
                        DNN.LW(f'lay{j+1}',
                               delay=list(layDel[i, j][0])
                               if isTrue(layDel[i, j])
                               else [0],
                               W=LW[i, j])
                    )
                j += 1

            layers.append(
                DNN.LAY(f'lay{i+1}',
                        cnn,
                        b=B[i, 0] if isTrue(b_cnn[i, 0]) else '-',
                        neuronN=int(lay[i, 0]),
                        isOut=True if isTrue(out_cnn[0, i]) else False,
                        tf=TF.resTF(str(lay[i, 1]))
                        )
            )
            i += 1

        dnn = DNN(inputs, layers, dataDivRat=dataDivRat)

        if trg is not None and inps is None:
            DNN._raiseException(
                "[ DNN.MATLAB ]: 'trg' cannot be set when 'inps' is None "
                "[ hint: pass 'inps' together with 'trg', or call 'updIN' "
                "before 'updTRG' ]"
            )

        if inps is not None:
            dnn.updIN(inps)
            if isTrue(train_ind):
                tot_ind = (
                    train_ind.size +
                    (test_ind.size if isTrue(test_ind) else 0) +
                    (val_ind.size if isTrue(val_ind) else 0)
                )
                if tot_ind != dnn._Q:
                    DNN._raiseException(
                        f"[ DNN.MATLAB ]: inconsistent 'Q' ({dnn._Q}) with exported "
                        f"MATLAB indices count ({tot_ind}) "
                        "[ hint: check 'inps' samples size or MATLAB export 'Q' ]"
                    )
                # [ -1 since in MATLAB indices start from 1 ]
                dnn._trainRng = (train_ind.flatten() - 1)
                dnn._testRng = (test_ind.flatten() -
                                1) if isTrue(test_ind) else None
                dnn._validRng = (val_ind.flatten() -
                                 1) if isTrue(val_ind) else None
                dnn._updNe()
        if trg is not None:
            dnn.updTRG(trg)

        return dnn

    # static loc-hlp:

    @staticmethod
    def _to_3d_array(data: list | ndarray, err_prefix: str) -> ndarray:
        """Convert list or 1D/2D/3D ndarray to shape (Q, R, 1) with M_DTYPE."""

        if isinstance(data, ndarray) and data.ndim == 0:
            DNN._raiseException(
                f"[ {err_prefix} ] 0D scalar array is not supported.")

        if len(data) == 0:
            return np.empty((0, 0, 1), dtype=DNN.M_DTYPE)
        try:
            arr = np.asarray(data, dtype=DNN.M_DTYPE)
            if arr.ndim == 1:       # (Q,) -> (Q, 1, 1)
                return arr.reshape(arr.shape[0], 1, 1)
            elif arr.ndim == 2:     # (Q, R) -> (Q, R, 1)
                return arr.reshape(arr.shape[0], arr.shape[1], 1)
            elif arr.ndim == 3 and arr.shape[2] == 1:
                return arr
            else:
                raise ValueError("Unsupported array dimensions")
        except Exception as exc:
            DNN._raiseException(f"[ {err_prefix} ] Apparently, the sample "
                                "contains elements with different or unsupported dimensions.")

    @staticmethod
    def _raiseException(msg: str):
        msg = f"{Col.FGRED}{msg}{Col.ENDC}"
        raise DNNError(msg)

    @staticmethod
    def _raiseWrn(msg: str):
        msg = f"{Col.FGYELLOW}{msg}{Col.ENDC}"
        raise DNNError(msg)

    @staticmethod
    def _printWrn(msg: str):
        msg = f"{Col.FGYELLOW}{msg}{Col.ENDC}"
        print(msg)
