# ##################################################################### #
#                                                                       #
#  DNN_G - 'D'ynamic 'N'eural 'N'etwork 'G'graphical tools              #
#                                                                       #
#  @author: Pisekov Dmitriy                                             #
#           dimonpokemon81 (github)                                     #
#           pisekovdmitriy@gmail.com                                    #
#                                                                       #
# ##################################################################### #

import matplotlib.pyplot as plt  # (pip or pip3) install matplotlib
from numpy import ndarray as ndarray
from sympy import latex as latex  # (pip or pip3) install sympy
from PyQt5 import QtWidgets      # (pip or pip3) install PyQt5
from matplotlib.widgets import Button
from matplotlib.offsetbox import TextArea, DrawingArea, AnnotationBbox
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import numpy as np
from numpy.polynomial import Polynomial


class GNR:  # Graph Network Representation

    def __init__(self, net, mathRep=True, startScale=1):

        # global

        self.__mathRep = mathRep
        self.__startScale = startScale
        self.__WH = 0
        self.__wW = 0
        self.__wH = 0
        self.__stX = 0
        self.__stY = 0
        self.__maxW = 0
        self.__maxH = 0
        self.__Wc = 1
        self.__Hc = 1
        self.__linesZorder = 1000
        self.__nodeZorder = 2000
        self.__butZorder = 10001
        self.__mathTxtZorder = 3000
        self.__mathTxt1 = None
        self.__mathTxtBox1 = None
        self.__mathTxt2 = None
        self.__mathTxtBox2 = None
        # some prop:
        self.__inpLnCol = "darkgray"
        self.__inLayLnCol = 'gray'
        self.__layRecLnCol = 'gray'
        self.__wLnCol = 'gray'
        self.__outLnCol = "darkgray"
        # some k-coefficients
        self.__scaleFact = startScale  # def or extern start scale
        self.__lw_k = 1.1              # def lines weight
        self.__ndr_k = 0.05            # def node radius
        self.__WH_k = 0.08             # weight size (global)
        self.__linePadSt_k = 0.4       # start line padding
        self.__linePadStep_k = 0.3     # step line padding
        #
        self.__clc = []
        self.__STK = []
        self.__LNSTK = []
        self.__ACTLNSTK = []
        self.__drgStt = GNR.DRG_UNK
        self.__wasDragged = False
        self.__clickCnt = 0
        self.__lstX = 0
        self.__lstY = 0
        self.__net = net
        self.__last_mouse_ev = None
        self.__fig = plt.figure()
        self.__fig.canvas.manager.set_window_title(
            f"'D'ynamic 'N'euron 'N'etwork")
        self.__hideToolBar()
        # events
        self.__fig.canvas.mpl_connect('resize_event', self.__draw)
        self.__fig.canvas.mpl_connect('button_press_event',
                                      self.__onMouseTouch)
        self.__fig.canvas.mpl_connect('button_release_event',
                                      self.__onMouseRelease)
        self.__fig.canvas.mpl_connect('motion_notify_event',
                                      self.__onMouseMove)
        self.__fig.canvas.mpl_connect('pick_event', self.__onPick)
        #
        self.__fix()
        #
        self.__draw(None, True)
        # buttons:
        self.__setUpdButt()

        if mathRep:
            self.__mathRepFun()

        plt.show()

    def __mathRepFun(self):

        if self.__mathTxtBox1 is None:

            txt1 = r"$\mathbf{a}^{m}(t) = \mathbf{F}^{m}(\mathbf{n}^{m}(t)) $"

            self.__mathTxt1 = TextArea(txt1,
                                       textprops=dict(color="gray",
                                                      va='center',
                                                      ha='center',
                                                      size=12
                                                      ))
            self.__mathTxtBox1 = AnnotationBbox(self.__mathTxt1, xy=(0.02, 0.92),
                                                bboxprops=dict(
                fc="white",
                ec="white",
                lw=0.3,
                boxstyle="round,pad=0.8,rounding_size=0.2"),
                xycoords='figure fraction',
                box_alignment=(0, 0)
            )

            txt2 = r"$\mathbf{n}^{m}(t) = \sum_{l{\in}L_{m}^{f}} \hspace{0.2} " \
                r"\sum_{d{\in}DL_{m,l}} \mathbf{LW}^{m,l}(d)\mathbf{a}^{l}(t-d)" \
                r" + \sum_{l{\in}I_{m}}\hspace{0.2}\sum_{d{\in}DI_{m,l}}" \
                r"\mathbf{IW}^{m,l}(d)\mathbf{p}^{l}(t-d) + \mathbf{b}^{m}$"

            self.__mathTxt2 = TextArea(txt2,
                                       textprops=dict(color="gray",
                                                      va='center',
                                                      ha='center',
                                                      size=12
                                                      ))
            self.__mathTxtBox2 = AnnotationBbox(self.__mathTxt2, xy=(0.02, 0.03),
                                                bboxprops=dict(
                fc="white",
                ec="white",
                lw=0.3,
                boxstyle="round,pad=0.8,rounding_size=0.2"),
                xycoords='figure fraction',
                box_alignment=(0, 0)
            )

            self.__fig.add_artist(self.__mathTxtBox1)
            self.__mathTxtBox1.set_zorder(self.__mathTxtZorder)
            self.__fig.add_artist(self.__mathTxtBox2)
            self.__mathTxtBox2.set_zorder(self.__mathTxtZorder)

    def __freeTxt(self, id, x, y, txt, sz):

        if hasattr(self, id) == False:
            setattr(self, id, None)

        obj = getattr(self, id)

        if obj is None:

            _txt = TextArea(txt,
                            textprops=dict(color="gray",
                                           va='center',
                                           ha='center',
                                           size=sz
                                           ))
            obj = AnnotationBbox(_txt, xy=(x, y),
                                 bboxprops=dict(
                fc="none",
                ec="none",
                boxstyle="square,pad=0"),
                xycoords='figure pixels',
                box_alignment=(0, 0)
            )
            setattr(self, id, obj)
            self.__fig.add_artist(obj)
            obj.set_zorder(self.__mathTxtZorder)

        obj.get_children()[0]._text.set_fontsize(sz)
        obj.xybox = (x, y)

    def __fix(self):

        # this fix is primarily serves for the 'DrawingArea' correction,
        # since init width/height not match with created
        # 'DrawingArea-Bbox' width/height

        self.__fig.canvas.draw()
        da = DrawingArea(width=10, height=10, clip=False)
        self.__fig.add_artist(da)
        (w, h, xd, yd) = da.get_extent(self.__fig.canvas.get_renderer())
        self.__fig.clear()
        self.__Wc = 10/w
        self.__Hc = 10/h

    def __hideToolBar(self):
        win = None
        try:
            win = self.__fig.canvas.manager.window
        except AttributeError:
            win = None
        try:
            win = self.__fig.canvas.window()
        except AttributeError:
            win = None
        if win is not None:
            toolbar = win.findChild(QtWidgets.QToolBar)
            toolbar.setVisible(False)

    def __getObjFromSTK(self, id) -> list | None:

        for e in self.__STK:
            if e[0] == id:
                return e

    def __custom_picker(self, artist, mouseevent):
        # [ very useful ]
        bbox = artist.get_window_extent()
        hit = bbox.contains(mouseevent.x, mouseevent.y)
        return hit, {}

    def __IWB_block(self, locId, x=0, y=0, w=40, h=40, IW='IN',
                    id='', m='', vAlgn=False, Lc=True, Rc=True,
                    lnId=None, picked=True, fsz=None) -> list:

        y = self.__wH - y

        if vAlgn:
            y = y+(h/2)

        H = self.__WH
        tpad = H*0.04

        obj = self.__getObjFromSTK(locId)
        stk = None

        if obj == None:

            stk = []
            stk.append(locId)

            da = DrawingArea(width=w*self.__Wc, height=h*self.__Hc,
                             clip=False)
            stk.append(da)
            #
            _id = TextArea(id,
                           textprops=dict(color="white", va='top'))
            stk.append(_id)
            da.add_artist(_id)
            _iw = TextArea(IW,
                           textprops=dict(color="white",
                                          va='center',
                                          ha='center'
                                          ))
            stk.append(_iw)
            da.add_artist(_iw)
            _m = TextArea(m,
                          textprops=dict(color="white", va='bottom'))
            stk.append(_m)
            da.add_artist(_m)
            #
            if Lc:
                lc = Circle((x, y-H/2), zorder=self.__nodeZorder,
                            color="gray", transform=None)
                stk.append(lc)
                self.__fig.add_artist(lc)
            else:
                stk.append(None)
            if Rc:
                rc = Circle((x+w, y-H/2), zorder=self.__nodeZorder,
                            color="gray", transform=None)
                stk.append(rc)
                self.__fig.add_artist(rc)
            else:
                stk.append(None)
            #
            ab = AnnotationBbox(da, xy=(x, y),
                                bboxprops=dict(
                                    fc="darkgray", ec="black", lw=0.5,
                                    boxstyle="round,pad=0,rounding_size=0.2"),
                                xycoords='figure pixels',
                                pad=0,
                                box_alignment=(0, 1)
                                )
            stk.append(ab)
            self.__fig.add_artist(ab)
            self.__STK.append(stk)
            if picked:
                ab.set_picker(self.__custom_picker)
                ab.pickEv = id if lnId is None else lnId
        else:
            da = obj[1]
            _id = obj[2]
            _iw = obj[3]
            _m = obj[4]
            lc = obj[5]
            rc = obj[6]
            ab = obj[7]

        #
        da.set_width(w*self.__Wc)
        da.set_height(h*self.__Hc)
        #
        _id.set_offset((x+tpad, y-tpad))
        _id._text.set_fontsize(H*0.13)
        _iw.set_offset((x+w/2, y-h/2-tpad))
        _iw._text.set_fontsize(H*0.40 if fsz is None else H*fsz)
        _m.set_offset((x+tpad, y-h))
        _m._text.set_fontsize(H*0.12)
        #
        if Lc:
            lc.set_center((x, y-h/2))
            lc.set_radius(H*self.__ndr_k)
        if Rc:
            rc.set_center((x+w, y-h/2))
            rc.set_radius(H*self.__ndr_k)
        #
        ab.xybox = (x, y)
        clip_area = ab.get_window_extent()
        _id._text.set_clip_box(clip_area)
        _iw._text.set_clip_box(clip_area)
        _m._text.set_clip_box(clip_area)

        return (obj, True) if obj is not None else (stk, False)

    def __SumDel_block(self, locId, x=0, y=0, w=40, h=40, isSum=False,
                       vAlgn=False, lay=None, cnn=None, lnId=None, picked=True):

        y = self.__wH - y

        if vAlgn:
            y = y+(h/2)

        obj = self.__getObjFromSTK(locId)

        if obj == None:

            stk = []
            stk.append(locId)

            da = DrawingArea(width=w*self.__Wc, height=h*self.__Hc,
                             clip=False)
            stk.append(da)
            #
            crc = Circle((x+w/2, y-h/2), edgecolor='black', lw=0.5,
                         facecolor="darkgray", transform=None)
            stk.append(crc)
            da.add_artist(crc)
            if picked:
                crc.set_picker(True)
                crc.pickEv = id if lnId is None else lnId
            #
            if not isSum:
                txt = '0'
                if cnn is not None and len(cnn._delay) > 1:
                    isOrdered = True
                    prv = cnn._delay[0]
                    for d in cnn._delay:
                        if (d-prv) > 1:
                            isOrdered = False
                            break
                        prv = d
                    if isOrdered:
                        txt = f'{cnn._delay[0]}:{cnn._delay[(len(cnn._delay)-1)]}'
                    else:
                        txt = f'{cnn._delay[0]}..{cnn._delay[(len(cnn._delay)-1)]}'
                else:
                    txt = f'{cnn._delay[0]}'

                if self.__mathRep:
                    txt += '\n'
                    c = 'I' if cnn._isIW else 'L'
                    txt += fr'$\mathbf{{D{c}}}_{{{lay._idx+1},{{{cnn._cnnRef._idx+1}}}}}$'
            else:
                txt = '+'
            crc_txt = TextArea(txt,
                               textprops=dict(color="white",
                                              va='center',
                                              ha='center'
                                              ))
            stk.append(crc_txt)
            da.add_artist(crc_txt)
            #
            lc = Circle((x, y-h/2), zorder=self.__nodeZorder,
                        color="gray", transform=None)
            stk.append(lc)
            self.__fig.add_artist(lc)
            rc = Circle((x+w, y-h/2), zorder=self.__nodeZorder,
                        color="gray", transform=None)
            stk.append(rc)
            self.__fig.add_artist(rc)
            #
            ab = AnnotationBbox(da, xy=(x, y),
                                xycoords='figure pixels',
                                pad=0,
                                box_alignment=(0, 1),
                                frameon=False
                                )
            stk.append(ab)
            self.__fig.add_artist(ab)
            self.__STK.append(stk)
        else:
            da = obj[1]
            crc = obj[2]
            crc_txt = obj[3]
            lc = obj[4]
            rc = obj[5]
            ab = obj[6]

        #
        da.set_width(w*self.__Wc)
        da.set_height(h*self.__Hc)
        #
        crc.set_center((x+w/2, y-h/2))
        crc.set_radius(h/2)
        #
        crc_txt.set_offset((x+w/2, y-h/2))
        if not isSum:
            crc_txt._text.set_fontsize(h*0.18)
        else:
            crc_txt._text.set_fontsize(h*0.54)
        #
        lc.set_center((x, y-h/2))
        lc.set_radius(h*self.__ndr_k)
        rc.set_center((x+w, y-h/2))
        rc.set_radius(h*self.__ndr_k)
        #
        ab.xybox = (x, y)
        clip_area = ab.get_window_extent()
        crc_txt._text.set_clip_box(clip_area)

    def __F_block(self, locId, lay, x=0, y=0, w=40, h=80,
                  funName='', m='', vAlgn=False, lnId='', picked=True):

        txt = 'F'
        fsz = None
        if self.__mathRep:
            fsz = 0.5
            _m = lay._idx+1
            txt = rf'$\mathbf{{F}}^{{{_m}}}$'

        (obj, isInit) = self.__IWB_block(locId, x, y, w, h, txt,
                                         funName, m, False, True, True,
                                         lnId=lnId)
        # correction:
        H = self.__WH
        id = obj[2]
        tp = obj[3]
        mtx = obj[4]
        id._text.set_fontsize(H*0.14)
        tp._text.set_fontsize(H*(0.95 if fsz is None else fsz))
        mtx._text.set_fontsize(H*0.13)

        # when i decide to draw function picture
        # i can do something like this:
        if isInit:
            # append to 'obj' DrawingArea (or other)
            pass
        else:
            # upadate obj[8]
            pass

        pass

    def __LAY_block(self, locId, lay, b: 'GNR.B', x=0, y=0,
                    w=100, h=100, vAlgn=False):

        _Y = y
        _x = x
        _y = y

        y = self.__wH - y

        if vAlgn:
            y = y+(h/2)

        H = self.__WH

        obj = self.__getObjFromSTK(locId)
        stk = []

        if obj == None:

            stk.append(locId)
            da = DrawingArea(width=w*self.__Wc, height=h*self.__Hc,
                             clip=False)
            stk.append(da)
            ab = AnnotationBbox(da, xy=(x, y),
                                bboxprops=dict(
                                    fc="white", ec="gray", lw=1, ls='--',
                                    boxstyle="round,pad=0,rounding_size=0.5"),
                                xycoords='figure pixels',
                                pad=0,
                                frameon=False,  # here frame on/off
                                box_alignment=(0, 1)
                                )
            stk.append(ab)
            self.__fig.add_artist(ab)
            self.__LNSTK.append([
                f'LAY:{lay._idx}',
                ab,
                '',
                0,
            ])
        else:
            da = obj[1]
            ab = obj[2]

        #
        da.set_width(w*self.__Wc)
        da.set_height(h*self.__Hc)
        ab.xybox = (x, y)

        # ---------------------

        #
        #  Note: all *._g_*_x1x2y1y2 are adjusted for plt.plot()
        #        (0,0) is left-bottom
        #

        lay._g_lay_x1 = _x
        lay._g_lay_x2 = _x + w
        lay._g_lay_w = w
        lay._g_lay_y1 = self.__wH - _y
        lay._g_lay_y2 = lay._g_lay_y1 - h

        _x += b.l_vPad
        _y += b.l_hPad
        _y_st = _y

        stk_id = 1
        lnId = ''

        for cnn in lay._cnn:

            if obj == None:
                lnId = [f'{cnn._id}:{lay._id}',
                        f'{cnn._id}:{lay._id}:del:w']

            self.__SumDel_block(f'{locId}_{stk_id}', _x, _y,
                                self.__WH, self.__WH, isSum=False, lay=lay, cnn=cnn,
                                lnId=lnId)
            cnn._g_del_x1 = _x
            cnn._g_del_x2 = _x+self.__WH-2
            cnn._g_del_y1 = self.__wH - _y - self.__WH + self.__WH/2
            cnn._g_del_y2 = cnn._g_del_y1
            _y += self.__WH + b.hPad
            stk_id += 1

        # W
        _y = _y_st
        _x += self.__WH + b.vPad
        for cnn in lay._cnn:

            if obj == None:
                lnId = [f'{cnn._id}:{lay._id}',
                        f'{cnn._id}:{lay._id}:del:w']

            fsz = None
            txt = 'W'
            if self.__mathRep:
                fsz = 0.2
                m = lay._idx+1
                l = cnn._cnnRef._idx+1
                if cnn._isIW:
                    txt = rf'$\mathbf{{IW}}^{{{m},{l}}}$'
                else:
                    txt = rf'$\mathbf{{LW}}^{{{m},{l}}}$'

            self.__IWB_block(f'{locId}_{stk_id}',
                             _x, _y, self.__WH, self.__WH, IW=txt,
                             id=cnn._id,
                             m=f'({cnn._W.shape[0]}x{cnn._W.shape[1]})'
                             if cnn._W is not None
                             else '(0x0)',
                             lnId=lnId,
                             fsz=fsz)
            cnn._g_w_x1 = _x
            cnn._g_w_x2 = _x+self.__WH
            cnn._g_w_y1 = self.__wH - _y - self.__WH + self.__WH/2
            cnn._g_w_y2 = cnn._g_w_y1
            _y += self.__WH + b.hPad
            stk_id += 1

        # B
        if not lay._noBias:

            txt = 'B'
            if self.__mathRep:
                fsz = 0.3
                m = lay._idx+1
                txt = rf'$\mathbf{{B}}^{{{m}}}$'

            self.__IWB_block(f'{locId}_{stk_id}',
                             _x, _y, self.__WH, self.__WH, IW=txt, Lc=False,
                             m=f'({lay._b.shape[0]}x{lay._b.shape[1]})',
                             picked=False, fsz=fsz)
            lay._g_b_x1 = _x
            lay._g_b_x2 = _x+self.__WH
            lay._g_b_y1 = self.__wH - _y - self.__WH + self.__WH/2
            lay._g_b_y2 = lay._g_b_y1
            stk_id += 1

        # summ
        _x += self.__WH + b.vPad
        mid = _Y + b.pureH/2-self.__WH/2
        self.__SumDel_block(f'{locId}_{stk_id}', _x, mid,
                            self.__WH, self.__WH, isSum=True, cnn=cnn,
                            picked=False)
        lay._g_sum_x1 = _x
        lay._g_sum_x2 = _x+self.__WH - 2
        lay._g_sum_y1 = self.__wH - mid - self.__WH + self.__WH/2
        lay._g_sum_y2 = lay._g_sum_y1
        stk_id += 1

        if self.__mathRep:
            self.__freeTxt(f'n{lay._idx}',
                           lay._g_sum_x1+self.__WH*0.6,
                           lay._g_sum_y2+self.__WH*0.7,
                           fr'$\mathbf{{n}}^{{{lay._idx+1}}}$', self.__WH*0.25)
        # fun
        _x += self.__WH + b.vPad
        mid = _Y + b.pureH/2-self.__WH*2/2

        if obj == None:
            lnId = [f'{lay._id}:{lay._id}']
            for _lay in self.__net._layers:
                if _lay._id != lay._id:
                    for cnn in _lay._cnn:
                        if cnn._id == lay._id:
                            lnId.append(f'{cnn._id}:{_lay._id}')
                            break
            lnId.append(f'out:{lay._id}')

        self.__F_block(f'{locId}_{stk_id}', lay, _x, mid, self.__WH, self.__WH*2,
                       funName=lay._tf(), m=f'({lay._neuronN}x1)',
                       lnId=lnId)
        lay._g_f_x1 = _x
        lay._g_f_x2 = _x+self.__WH
        lay._g_f_y1 = self.__wH - mid - self.__WH
        lay._g_f_y2 = lay._g_f_y1

        if self.__mathRep:
            self.__freeTxt(f'a{lay._idx}',
                           lay._g_f_x1+self.__WH*0.6,
                           lay._g_f_y1+2*self.__WH*0.6,
                           fr'$\mathbf{{a}}^{{{lay._idx+1}}}$', self.__WH*0.25)

        # lines:

        st = 3

        for cnn in lay._cnn:
            # del -> w
            if obj == None:
                art = Line2D(
                    [cnn._g_del_x2, cnn._g_w_x1],
                    [cnn._g_del_y2, cnn._g_w_y1],
                    clip_on=False,
                    color=self.__inLayLnCol,
                    transform=None,
                    lw=self.__lw_k
                )
                self.__fig.add_artist(art)
                art.zorder = self.__linesZorder
                stk.append(art)
                self.__LNSTK.append([
                    f'{cnn._id}:{lay._id}:del:w',
                    art,
                    art.get_color(),
                    art.get_linewidth()
                ])
            else:
                art = obj[st]
                art.set_xdata([cnn._g_del_x2, cnn._g_w_x1])
                art.set_ydata([cnn._g_del_y2, cnn._g_w_y1])
            st += 1
            # w -> sum
            if obj == None:
                art = Line2D(
                    [cnn._g_w_x2, lay._g_sum_x1],
                    [cnn._g_w_y2, lay._g_sum_y1],
                    clip_on=False,
                    color=self.__inLayLnCol,
                    transform=None,
                    lw=self.__lw_k
                )
                self.__fig.add_artist(art)
                art.zorder = self.__linesZorder
                stk.append(art)
            else:
                art = obj[st]
                art.set_xdata([cnn._g_w_x2, lay._g_sum_x1])
                art.set_ydata([cnn._g_w_y2, lay._g_sum_y1])
            st += 1

        # bias -> sum
        if not lay._noBias:
            if obj == None:
                art = Line2D(
                    [lay._g_b_x2, lay._g_sum_x1],
                    [lay._g_b_y2, lay._g_sum_y1],
                    clip_on=False,
                    color=self.__inLayLnCol,
                    transform=None,
                    lw=self.__lw_k
                )
                self.__fig.add_artist(art)
                art.zorder = self.__linesZorder
                stk.append(art)
            else:
                art = obj[st]
                art.set_xdata([lay._g_b_x2, lay._g_sum_x1])
                art.set_ydata([lay._g_b_y2, lay._g_sum_y1])
            st += 1

        # sum -> f
        if obj == None:
            art = Line2D(
                [lay._g_sum_x2, lay._g_f_x1],
                [lay._g_sum_y2, lay._g_f_y1],
                clip_on=False,
                color=self.__inLayLnCol,
                transform=None,
                lw=self.__lw_k
            )
            self.__fig.add_artist(art)
            art.zorder = self.__linesZorder
            stk.append(art)
        else:
            art = obj[st]
            art.set_xdata([lay._g_sum_x2, lay._g_f_x1])
            art.set_ydata([lay._g_sum_y2, lay._g_f_y1])
        st += 1

        # layer-text
        padL = H*0.48
        padB = H*0.3

        txt = f'{lay._id}'
        if self.__mathRep:
            fsz = 0.2
            m = lay._idx+1
            txt = rf'${lay._id}^{{{m}}}$'

        if obj == None:
            art = self.__fig.text(lay._g_lay_x1+padL, lay._g_lay_y2+padB,
                                  txt,
                                  fontsize=self.__WH*0.2,
                                  color='white',
                                  clip_on=True,
                                  horizontalalignment='left',
                                  verticalalignment='bottom',
                                  transform=None,
                                  bbox=dict(boxstyle='round',
                                            facecolor='darkgray',
                                            edgecolor='black',
                                            lw=0.5,
                                            pad=0.4))
            self.__fig.add_artist(art)
            art.zorder = self.__linesZorder
            stk.append(art)
            art.set_picker(True)
            if obj == None:
                lnId = [f'LAY:{lay._idx}',
                        lay._id, f'{lay._id}:{lay._id}']
                # collect input lines:
                for cnn in lay._cnn:
                    if cnn._isIW == True:
                        lnId.append(cnn._id)
                # collect lines for layer
                for _lay in self.__net._layers:
                    if _lay._id != lay._id:
                        for cnn in _lay._cnn:
                            if cnn._id == lay._id:
                                lnId.append(f'{cnn._id}:{_lay._id}')
                                break
                lnId.append(f'out:{lay._id}')
                art.pickEv = lnId
        else:
            art = obj[st]
            art.set_position((lay._g_lay_x1+padL, lay._g_lay_y2+padB))
            art.set_fontsize(self.__WH*(0.2 if not self.__mathRep else fsz))
        st += 1

        # addition (init values)
        lay._g_linePadUp = H*self.__linePadSt_k
        lay._g_linePadDown = H*self.__linePadSt_k

        if obj == None:
            self.__STK.append(stk)

    def __Butt(self, x, y, w, h, txt, cb, TR=False, fz=13):

        if TR:  # top-right-ancor
            x = self.__wW - x - w
            y = self.__wH - y - h

        fraction_rect = [x/self.__wW, y/self.__wH, h/self.__wW, w/self.__wH]
        butAx = self.__fig.add_axes(fraction_rect)
        # line reset fix:
        butAx.set_picker(True)
        butAx.pickEv = 'Butt'
        #
        butAx.zorder = self.__butZorder
        butAx.set_box_aspect(1)
        for spine in butAx.spines.values():
            spine.set_edgecolor('white')
        btn = Button(butAx, txt, color='darkgray',
                     hovercolor='lightgray')
        btn.label.set_color('white')
        btn.label.set_fontsize(fz)
        btn.on_clicked(cb)

        return btn

    def __setUpdButt(self, upd=False):

        wh = 26
        x1 = 10
        y1 = 10
        x2 = 10+3+26
        y2 = 10
        x3 = 10+2*3+2*26
        y3 = 10
        x4 = 10+3*3+3*26
        y4 = 10

        def _upd(but, x, y, TR=False):

            if TR:  # top-right-ancor
                x = self.__wW - x - wh
                y = self.__wH - y - wh

            fraction_rect = [x/self.__wW, y /
                             self.__wH, wh/self.__wW, wh/self.__wH]
            but.ax.set_position(fraction_rect)

        if not upd:
            self.__butZoomIn = self.__Butt(x1, y1, wh, wh, '+',
                                           self.__zoomIn, TR=True)
            self.__butCenter = self.__Butt(x2, y2, wh, wh, '⨁',
                                           self.__center, TR=True, fz=12)
            self.__butZoomOut = self.__Butt(x3, y3, wh, wh, '-',
                                            self.__zoomOut, TR=True)
            self.__butReset = self.__Butt(x4, y4, wh, wh, '↩',
                                          self.__reset, TR=True)
        else:
            _upd(self.__butZoomIn, x1, y1, TR=True)
            _upd(self.__butCenter, x2, y2, TR=True)
            _upd(self.__butZoomOut, x3, y3, TR=True)
            _upd(self.__butReset, x4, y4, TR=True)

    def __init(self):

        size = self.__fig.get_size_inches() * self.__fig.dpi
        self.__wW, self.__wH = size
        self.__WH = (self.__wH * self.__WH_k) * self.__scaleFact
        GNR.B.resizeUpd(self.__wW, self.__wH)
        GNR.B.scaleUpd(self.__scaleFact)

    class B:  # Blocks

        VPAD = 25
        hPad = 10
        vPad = 10
        l_hPad = 10
        l_vPad = 15

        def __init__(self, id, stX, stY, pureW, pureH):

            self.id = id
            self.stX = stX
            self.stY = stY
            self.pureW = pureW
            self.pureH = pureH

        def updStXY(self, x, y):

            self.stX += x
            self.stY += y

        def resizeUpd(W, H):

            # manual adjust

            GNR.B.VPAD = H*0.05
            GNR.B.hPad = H*0.02
            GNR.B.vPad = H*0.02
            GNR.B.l_hPad = H*0.02
            GNR.B.l_vPad = H*0.03

        def scaleUpd(scl):

            GNR.B.VPAD = GNR.B.VPAD*scl
            GNR.B.hPad = GNR.B.hPad*scl
            GNR.B.vPad = GNR.B.vPad*scl
            GNR.B.l_hPad = GNR.B.l_hPad*scl
            GNR.B.l_vPad = GNR.B.l_vPad*scl

    def __clcFun(self):

        #
        #  |i|*|d.w. |*|o|    . -> (v or h)pad
        #  |.|*|.... |*|.|
        #  |i|*|d.w.f|*|o|    * -> VPAD
        #      |.... |
        #      | .b. |
        #
        #  ...   ...

        B = GNR.B
        self.__clc = []
        if not self.__wasDragged:
            self.__stX = 0
            self.__stY = 0

        X = self.__stX
        Y = self.__stY

        # inputs

        tot = len(self.__net._inputs)
        pureW = self.__WH
        pureH = (tot*self.__WH)+((tot-1)*B.hPad)
        self.__clc.append(B('in', X, Y, pureW, pureH))
        self.__maxH = pureH

        # layers

        outTot = 0
        layersPureW = 0

        for lay in self.__net._layers:

            X += pureW + B.VPAD
            if lay._isOut:
                outTot += 1
            tot = len(lay._cnn)
            if not lay._noBias:
                tot += 1
            pureW = self.__WH*4 + 3*B.vPad + 2*B.l_vPad
            layTxtPad = 2*B.l_hPad
            pureH = (tot*self.__WH)+((tot-1)*B.hPad) + 3*B.l_hPad + layTxtPad
            if lay._noBias:
                pureH += B.l_hPad/2
            if 2*self.__WH + layTxtPad > pureH:  # minimum 2*self._WH +txt-pad for layer
                pureH = 2*self.__WH + 3*B.l_hPad + layTxtPad
            self.__clc.append(B('lay', X, Y, pureW, pureH))
            if pureH > self.__maxH:
                self.__maxH = pureH
            layersPureW += pureW

        # outs

        X += (pureW + B.VPAD)
        pureW = self.__WH
        pureH = (outTot*self.__WH)+((outTot-1)*B.hPad)
        self.__clc.append(B('out', X, Y, pureW, pureH))
        if pureH > self.__maxH:
            self.__maxH = pureH
        self.__maxW = X + pureW

        pass

    def __align(self):

        corX = 0
        corY = 0

        if self.__maxW < self.__wW:
            corX = (self.__wW - self.__maxW)/2
        else:
            corX = 20  # def
        if self.__maxH < self.__wH:
            corY = (self.__wH - self.__maxH)/2
        else:
            corY = 20  # def

        self.__stX += corX
        self.__stY += corY

        for b in self.__clc:
            b.updStXY(corX, corY)

    def __layAlign(self):

        for b in self.__clc:
            if b.id == 'lay':
                corY = 0
                if self.__maxH > b.pureH:
                    corY = (self.__maxH-b.pureH)/2
                    b.updStXY(0, corY)

    def __drawElm(self):

        b: GNR.B
        lay_idx = 0
        stk_id = 1

        def fromTo(fromLayId, fromIncl, toLayId,
                   toIncl, modeUp, x, y, rvr=False):

            def plus(lay):

                linePadUpStep = self.__WH*self.__linePadStep_k
                linePadDownStep = self.__WH*self.__linePadStep_k

                if modeUp:
                    lay._g_linePadUp += linePadUpStep
                else:
                    lay._g_linePadDown += linePadDownStep

            def add(lay):
                # go through upper path
                if modeUp:
                    x.append(lay._g_lay_x1 if not rvr else lay._g_lay_x2)
                    y.append(
                        lay._g_lay_y1 + lay._g_linePadUp)
                    x.append(lay._g_lay_x2 if not rvr else lay._g_lay_x1)
                    y.append(
                        lay._g_lay_y1 + lay._g_linePadUp)

                else:  # go through lower path
                    x.append(lay._g_lay_x1 if not rvr else lay._g_lay_x2)
                    y.append(
                        lay._g_lay_y2 - lay._g_linePadDown)
                    x.append(lay._g_lay_x2 if not rvr else lay._g_lay_x1)
                    y.append(
                        lay._g_lay_y2 - lay._g_linePadDown)

            st = False
            layers = self.__net._layers if not rvr \
                else reversed(self.__net._layers)

            for lay in layers:

                if not st and lay._id == fromLayId:
                    st = True
                    if fromIncl:
                        add(lay)
                        plus(lay)
                    # fromLayId == fromLayId case
                    if lay._id == toLayId:
                        if toIncl:
                            add(lay)
                        break
                elif st:
                    if lay._id == toLayId:
                        if toIncl:
                            add(lay)
                            plus(lay)
                        break
                    else:
                        add(lay)
                        plus(lay)

        def inpLines():

            nonlocal stk_id

            for inp in self.__net._inputs:

                layBreak = False

                for lay in self.__net._layers:

                    for cnn in lay._cnn:

                        if inp._id == cnn._id:

                            x = [inp._g_inp_x2]
                            y = [inp._g_inp_y2]

                            if lay._idx > 0:
                                fromTo(self.__net._layers[0]._id, True, lay._id, False,
                                       cnn._g_del_y1 >= inp._g_inp_y2, x, y)

                            x.append(cnn._g_del_x1)
                            y.append(cnn._g_del_y1)

                            obj = self.__getObjFromSTK(stk_id)

                            if obj == None:
                                art = Line2D(x, y,
                                             clip_on=False,
                                             color=self.__inpLnCol,
                                             transform=None,
                                             lw=self.__lw_k
                                             )
                                self.__fig.add_artist(art)
                                self.__STK.append([stk_id, art])
                                self.__LNSTK.append([
                                    [inp._id, f'{inp._id}:{lay._id}'],
                                    art,
                                    art.get_color(),
                                    art.get_linewidth()
                                ])
                                art.zorder = self.__linesZorder
                                stk_id += 1
                            else:
                                art = obj[1]
                                art.set_xdata(x)
                                art.set_ydata(y)
                                stk_id += 1

                            layBreak = True
                            break

                    if layBreak:
                        break

        def layLines():

            def drwLn(col, lnId=''):

                nonlocal stk_id

                obj = self.__getObjFromSTK(stk_id)

                if obj == None:
                    art = Line2D(x, y,
                                 clip_on=False,
                                 color=col,
                                 transform=None,
                                 lw=self.__lw_k
                                 )
                    self.__fig.add_artist(art)
                    self.__STK.append([stk_id, art])
                    art.zorder = self.__linesZorder
                    if lnId != '':
                        self.__LNSTK.append([
                            lnId,
                            art,
                            art.get_color(),
                            art.get_linewidth()
                        ])
                    stk_id += 1
                else:
                    art = obj[1]
                    art.set_xdata(x)
                    art.set_ydata(y)
                    stk_id += 1

            last = len(self.__net._layers)-1
            i = 0

            for lay in self.__net._layers:

                for cnn in lay._cnn:

                    if cnn._isIW == False:

                        if lay._id == cnn._id:  # self

                            x = [cnn._g_del_x1]
                            y = [cnn._g_del_y1]
                            fromTo(lay._id, True, cnn._id, False,
                                   cnn._g_del_y1 > lay._g_f_y2, x, y)
                            x.append(lay._g_f_x2)
                            y.append(lay._g_f_y2)
                            drwLn(self.__layRecLnCol, f'{lay._id}:{lay._id}')

                        else:
                            d = cnn._cnnRef._idx - lay._idx
                            x = [cnn._g_del_x1]
                            y = [cnn._g_del_y1]
                            id = [lay._id, f'{cnn._id}:{lay._id}']
                            if d >= 0:  # to nxt
                                fromTo(lay._id, True, cnn._id, True,
                                       cnn._g_del_y1 > cnn._cnnRef._g_f_y2, x, y)
                            elif d < -1:  # to prv (-1 -> first prv => skip)
                                fromTo(lay._id, False, cnn._id, False,
                                       cnn._g_del_y1 > cnn._cnnRef._g_f_y2, x, y, True)
                            x.append(cnn._cnnRef._g_f_x2)
                            y.append(cnn._cnnRef._g_f_y2)
                            drwLn(self.__wLnCol, id)

                if lay._isOut:
                    x = [lay._g_f_x2]
                    y = [lay._g_f_y2]
                    if i < last:  # not last
                        fromTo(lay._id, False,
                               self.__net._layers[last]._id, True,
                               True, x, y)
                    x.append(lay._g_out_x1)
                    y.append(lay._g_out_y1)
                    drwLn(self.__outLnCol, f'out:{lay._id}')
                i += 1

        # main blocks

        for b in self.__clc:

            if b.id == 'in':

                y = b.stY + self.__maxH/2-b.pureH/2

                for inp in self.__net._inputs:

                    txt = 'IN'
                    fsz = None
                    if self.__mathRep:
                        fsz = 0.3
                        m = inp._idx+1
                        txt = rf'$\mathbf{{P}}^{{{m}}}$'

                    self.__IWB_block(f'{stk_id}',
                                     b.stX, y, self.__WH,
                                     self.__WH, txt, id=inp._id, Lc=False,
                                     m=f'({inp._R}x{inp._Q})', fsz=fsz)
                    _y = self.__wH - y - self.__WH
                    inp._g_inp_x1 = b.stX
                    inp._g_inp_x2 = b.stX+self.__WH
                    inp._g_inp_y1 = _y+self.__WH/2
                    inp._g_inp_y2 = _y+self.__WH/2
                    y += b.hPad + self.__WH
                    stk_id += 1

            elif b.id == 'lay':

                self.__LAY_block(f'{stk_id}', self.__net._layers[lay_idx], b,
                                 b.stX, b.stY, b.pureW, b.pureH)
                lay_idx += 1
                stk_id += 1

            elif b.id == 'out':

                y = b.stY + self.__maxH/2-b.pureH/2

                for out in self.__net._layers:
                    if out._isOut:
                        self.__IWB_block(f'{stk_id}',
                                         b.stX, y, self.__WH,
                                         self.__WH, id=out._id, Rc=False,
                                         IW='O', m=f'({out._neuronN}x{1})',
                                         lnId=f'out:{out._id}')
                        _y = self.__wH - y - self.__WH
                        out._g_out_x1 = b.stX
                        out._g_out_x2 = b.stX+self.__WH
                        out._g_out_y1 = _y+self.__WH/2
                        out._g_out_y2 = _y+self.__WH/2
                        y += b.hPad + self.__WH
                        stk_id += 1

        # intermediate lines:

        inpLines()
        layLines()

    def __draw(self, ev, init=False):

        self.__init()
        self.__clcFun()
        self.__layAlign()
        if not self.__wasDragged:
            self.__align()
        self.__drawElm()
        if not init:
            self.__setUpdButt(True)

    def __zoomIn(self, ev):

        if self.__scaleFact < 3.9:
            self.__scaleFact += 0.1
        self.__draw(None)
        self.__fig.canvas.draw_idle()

    def __center(self, ev):

        self.__wasDragged = False
        self.__draw(None)
        self.__fig.canvas.draw_idle()

    def __zoomOut(self, ev):

        if self.__scaleFact > 0.2:
            self.__scaleFact -= 0.1
        self.__draw(None)
        self.__fig.canvas.draw_idle()

    def __reset(self, ev):

        self.__wasDragged = False
        self.__scaleFact = self.__startScale
        self.__draw(None)
        self.__fig.canvas.draw_idle()

    DRG_UNK = 0
    DRG_START = 1
    DRG_PRC = 2
    DRG_END = 3

    def __onMouseTouch(self, ev):

        self.__drgStt = GNR.DRG_START
        self.__lstX = ev.x
        self.__lstY = ev.y

    def __onMouseRelease(self, ev):

        if self.__drgStt == GNR.DRG_PRC:
            self.__clickCnt = 0

        if self.__clickCnt > 1:
            if len(self.__ACTLNSTK) > 0:
                self.__markLineReset()
                self.__fig.canvas.draw_idle()
            self.__clickCnt = 0
        else:
            self.__clickCnt += 1

        self.__drgStt = GNR.DRG_END

    def __onMouseMove(self, ev):

        if self.__drgStt == GNR.DRG_START or self.__drgStt == GNR.DRG_PRC:
            self.__drgStt = GNR.DRG_PRC
            self.__wasDragged = True
            dx = ev.x - self.__lstX
            dy = -(ev.y - self.__lstY)
            self.__stX += dx
            self.__stY += dy
            self.__lstX = ev.x
            self.__lstY = ev.y
            self.__draw(None)
            self.__fig.canvas.draw_idle()

    def __markLineReset(self):

        for ln in self.__ACTLNSTK:
            art = ln[1]
            if isinstance(art, AnnotationBbox):
                art.patch.set_visible(False)
            else:
                art.set_color(ln[2])
                art.set_linewidth(ln[3])
                art.set_zorder(self.__linesZorder)

        self.__ACTLNSTK = []

    def __applyLineMark(self, art):

        if isinstance(art, AnnotationBbox):
            art.patch.set_visible(True)
        else:
            art.set_color('#FFA07A')
            # art.set_color("#188AD6")
            art.set_zorder(self.__linesZorder+100)
            art.set_linewidth(1.2)

    def __markLine(self, id):

        def check(id1, id2) -> bool:

            if isinstance(id1, list):
                if isinstance(id2, list):
                    for _id1 in id1:
                        for _id2 in id2:
                            if (_id1 == _id2):
                                return True
                else:
                    for id in id1:
                        if id == id2:
                            return True
            elif isinstance(id2, list):
                for id in id2:
                    if id == id1:
                        return True
            else:
                return id1 == id2

            return False

        self.__markLineReset()

        for ln in self.__LNSTK:
            if check(ln[0], id):
                self.__ACTLNSTK.append(ln)
                self.__applyLineMark(ln[1])

        self.__fig.canvas.draw_idle()

    def __onPick(self, ev):

        # dbg
        # print(f"..... {ev.artist.pickEv}")

        # [fix] prevent twice event appearing
        # when click on layer-id text and button line reset fix
        if ev.mouseevent == self.__last_mouse_ev or \
                ev.artist.pickEv is None:
            return
        self.__last_mouse_ev = ev.mouseevent

        if ev.artist.pickEv == 'Butt':
            self.__clickCnt = 0
            return

        self.__markLine(ev.artist.pickEv)
        self.__clickCnt = 0


def plotDot(ax_obj, pt, size=15, color='blue',
            valTxtOn=False, valTxtRound=10, axesOn=False):
    px, py = pt
    ax_obj.scatter([px], [py], s=size, color=color, zorder=5)
    if valTxtOn:
        ax_obj.annotate(
            f"{round(py, valTxtRound)}",
            xy=(px, py),
            xytext=(0, 4),
            textcoords="offset points",
            ha='center',
            va='bottom',
            fontsize=8,
            color=color,
            zorder=6
        )
    if axesOn:
        ax_obj.axvline(x=px, color=color,
                       linestyle='--', linewidth=0.8, alpha=0.7)
        ax_obj.axhline(y=py, color=color, linestyle='--',
                       linewidth=0.8, alpha=0.7)


def trainGraph(cmmData, dynVar, dynData, validTestData=None,
               hdTxt='head-txt',
               winTxt='win-txt'):
    """
    Training curves: [ sqE / test / valid ] + [ G ] + [ dynVar... ]

    `cmmData` -> [ [trainPrf, grad], ... ]
    `dynVar`  -> [ 'α', 'μ', ... N ]
    `dynData` -> [ [v, ... N], ... ]
    `validTestData` -> [ [validPrf, ...], [testPrf, ...], validRiseAt ]
    """

    if validTestData is None:
        validTestData = [[], [], -1]

    def getMinxy(a):

        finite_idx = np.where(np.isfinite(a))[0]
        if len(finite_idx) == 0:
            return None
        min_i = finite_idx[np.argmin(a[finite_idx])]
        return [int(min_i), float(a[min_i])]

    μSqEGdata = cmmData
    l = len(μSqEGdata)
    if l == 0:
        return
    dynVarLen = 0
    if dynVar is not None:
        dynVarLen = len(dynVar)
    validRngData, testRngData, validRiseAt = validTestData
    #
    fig, ax = plt.subplots(nrows=1, ncols=2 + dynVarLen)
    fig.text(0.125, 0.93, hdTxt)
    x = np.arange(0, l, 1)
    last = μSqEGdata[l - 1]

    # --- Subplot 0: Performance (sqE, test, valid)
    y0 = np.array(μSqEGdata)[:, 0]
    leg = []
    ax[0].plot(x, y0)
    ax[0].set_xlabel('epoch')
    leg.append(f"sqE: {last[0]:.6E}")
    if len(testRngData) > 0:
        y01 = np.array(testRngData)
        ax[0].plot(x[:len(y01)], y01, color='green')
        leg.append(f"test: {y01[-1]:.6E}")
    if len(validRngData) > 0:
        y02 = np.array(validRngData)
        ax[0].plot(x[:len(y02)], y02, color='orange')
        leg.append(
            f"valid: {y02[-1]:.6E}")
    ax[0].legend(leg, loc="upper left", fontsize=8)

    # --- Subplot 1: Gradient (G)
    y1 = np.array(μSqEGdata)[:, 1]
    ax[1].plot(x, y1)
    ax[1].set_xlabel('epoch')
    ax[1].legend([f"G: {last[1]:.6E}"], loc="upper left", fontsize=8)
    min_y0 = getMinxy(y0)
    if min_y0 is not None:
        plotDot(ax[0], min_y0, size=15, color='blue',
                valTxtOn=True, valTxtRound=10)
    if len(validRngData) > 0 and 0 <= validRiseAt < len(y02):
        if np.isfinite(y02[validRiseAt]):
            plotDot(ax[0], [validRiseAt, y02[validRiseAt]],
                    size=30, color='orange', axesOn=True)
    min_y1 = getMinxy(y1)
    if min_y1 is not None:
        plotDot(ax[1], min_y1, size=15, color='blue',
                valTxtOn=True, valTxtRound=10)

    # --- Subplots 2+: Dynamic variables
    if dynVarLen > 0 and len(dynData) > 0:
        dynArr = np.asarray(dynData, dtype=float)
        if dynArr.ndim == 1:
            dynArr = dynArr.reshape(-1, 1)
        for i, d in enumerate(dynVar):
            y = dynArr[:, i]
            ax[2 + i].plot(x[:len(y)], y)
            ax[2 + i].set_xlabel('epoch')
            ax[2 + i].legend([f"{d}: {y[-1]:.6E}"],
                             loc="upper left", fontsize=8)
            min_yd = getMinxy(y)
            if min_yd is not None:
                plotDot(ax[2 + i], min_yd, size=15, color='blue',
                        valTxtOn=True, valTxtRound=10)
    #
    plt.subplots_adjust(wspace=0.3)
    fig.canvas.manager.set_window_title(f'{winTxt}')
    plt.show()


class CorrGraphIt:
    def __init__(self,
                 trg: ndarray,  # shape: ( Q, n, m )
                 out: ndarray,  # shape: ( Q, n, m )
                 e: ndarray,    # shape: ( Q, n, m )
                 layTxt: str = "lay",
                 trgCol: str = "blue",
                 outCol: str = "red",
                 eCol: str = "gray",
                 style: str = "line",  # dot or line
                 trgLineStyle: str = "--",
                 outLineStyle: str = "-",
                 classNames: list[str] | None = None):
        self.trg = trg
        self.out = out
        self.e = e
        self.layTxt = layTxt
        self.trgCol = trgCol
        self.outCol = outCol
        self.eCol = eCol
        self.style = style
        self.trgLineStyle = trgLineStyle
        self.outLineStyle = outLineStyle
        self.classNames = classNames


def corrGraph(its: list[CorrGraphIt], winTxt='win-head',
              alwaysByNeuron: bool = False):
    """
    Correlation graph (R=1: 2D vs q | R=2: 2D | R=3: 3D | R>3: neuron grid)

    `its` -> [ CorrGraphIt(trg, out, e, layTxt, ...), ... ]
    `alwaysByNeuron` -> True: force per-neuron grid even when R <= 3
    """

    if len(its) == 0:
        return

    valid_its = [
        it for it in its
        if it.trg is not None and it.out is not None and
        it.e is not None and it.trg.shape[1] > 0
    ]
    if len(valid_its) == 0:
        return

    cols = len(valid_its)
    max_r = max(it.trg.shape[1] for it in valid_its)
    has_grid = alwaysByNeuron or max_r > 3
    rows = max_r if has_grid else 1

    fig = plt.figure()
    fig.canvas.manager.set_window_title(winTxt)
    fig.suptitle(winTxt, x=fig.subplotpars.left, ha='left')
    fig.subplots_adjust(top=0.87, wspace=0.25)

    for c_idx, it in enumerate(valid_its):
        outN = it.trg.shape[1]
        Q = it.out.shape[0]

        def get_lbl(idx: int, default: str) -> str:
            if it.classNames is not None and idx < len(it.classNames):
                return it.classNames[idx]
            return default

        if it.style not in ("dot", "line"):
            raise ValueError(
                f"[ DNN_G.corrGraph ]: invalid style '{it.style}' "
                "(expected 'line' or 'dot')"
            )

        # CASE 1: R == 1  (x = q, y = t[0], a[0], |e| bars)
        if not alwaysByNeuron and outN == 1:
            ax = fig.add_subplot(rows, cols, c_idx + 1)
            ax.set_title(it.layTxt, loc='left', fontsize=10, pad=10)
            y_lbl = f"t,a,e [{it.classNames[0]}]" if (it.classNames is not
                                                      None and len(it.classNames) > 0)\
                else 't,a,e'
            ax.set(ylabel=y_lbl, xlabel='q')

            trg_0 = it.trg[:, 0, 0]
            out_0 = it.out[:, 0, 0]
            err_0 = it.e[:, 0, 0]

            if it.style == "dot":
                ax.plot(range(0, Q), trg_0, 'o', color=it.trgCol, markersize=8)
                ax.plot(range(0, Q), out_0, 'o',
                        color=it.outCol, markersize=6)
            else:
                ax.plot(range(0, Q), trg_0, color=it.trgCol, linewidth=1,
                        linestyle=it.trgLineStyle)
                ax.plot(range(0, Q), out_0, color=it.outCol, linewidth=1.5, alpha=0.7,
                        linestyle=it.outLineStyle)

            ax.bar(range(0, Q), np.abs(err_0),
                   width=0.5, color=it.eCol, alpha=0.5)
            ax.legend(['target (t)', 'output (a)',
                       f"error (e: {np.round(np.sum(err_0), 6)}) "],
                      loc="upper left", fontsize=8)

        # CASE 2: R == 2  (x = t[0], y = t[1]  vs  x = a[0], y = a[1])
        elif not alwaysByNeuron and outN == 2:
            ax = fig.add_subplot(rows, cols, c_idx + 1)
            ax.set_title(it.layTxt, loc='left', fontsize=10, pad=10)
            ax.set(xlabel=get_lbl(0, 'n:1'), ylabel=get_lbl(1, 'n:2'))

            tx, ty = it.trg[:, 0, 0], it.trg[:, 1, 0]
            ox, oy = it.out[:, 0, 0], it.out[:, 1, 0]

            if it.style == "dot":
                ax.plot(tx, ty, 'o', color=it.trgCol, markersize=8)
                ax.plot(ox, oy, 'o', color=it.outCol, markersize=6)
            else:
                ax.plot(tx, ty, color=it.trgCol, linewidth=1,
                        linestyle=it.trgLineStyle)
                ax.plot(ox, oy, color=it.outCol, linewidth=1.5, alpha=0.7,
                        linestyle=it.outLineStyle)

            for q in range(Q):
                ax.plot([tx[q], ox[q]], [ty[q], oy[q]],
                        color=it.eCol, linewidth=0.8, alpha=0.5, linestyle=':')

            e_norm = np.round(np.sum(np.linalg.norm(it.e[:, :, 0], axis=1)), 6)
            ax.legend(['target (t)', 'output (a)', f"error (|e|: {e_norm})"],
                      loc="upper left", fontsize=8)

        # CASE 3: R == 3  (3D: x = t[0], y = t[1], z = t[2])
        elif not alwaysByNeuron and outN == 3:
            ax = fig.add_subplot(rows, cols, c_idx + 1, projection='3d')
            ax.set_title(it.layTxt, loc='left', fontsize=10, pad=10)
            ax.set(xlabel=get_lbl(0, 'n:1'),
                   ylabel=get_lbl(1, 'n:2'),
                   zlabel=get_lbl(2, 'n:3'))

            tx, ty, tz = it.trg[:, 0, 0], it.trg[:, 1, 0], it.trg[:, 2, 0]
            ox, oy, oz = it.out[:, 0, 0], it.out[:, 1, 0], it.out[:, 2, 0]

            if it.style == "dot":
                ax.plot(tx, ty, tz, 'o', color=it.trgCol, markersize=8)
                ax.plot(ox, oy, oz, 'o', color=it.outCol, markersize=5)
            else:
                ax.plot(tx, ty, tz, color=it.trgCol,
                        linewidth=1, linestyle=it.trgLineStyle)
                ax.plot(ox, oy, oz, color=it.outCol, linewidth=1.5, alpha=0.7,
                        linestyle=it.outLineStyle)

            for q in range(Q):
                ax.plot([tx[q], ox[q]], [ty[q], oy[q]], [tz[q], oz[q]],
                        color=it.eCol, linewidth=0.8, alpha=0.5, linestyle=':')

            e_norm = np.round(np.sum(np.linalg.norm(it.e[:, :, 0], axis=1)), 6)
            ax.legend(['target (t)', 'output (a)', f"error (|e|: {e_norm})"],
                      loc="upper left", fontsize=8)

        # CASE 4: R > 3 or alwaysByNeuron=True (per-neuron rows x output cols)
        else:
            last_row_in_col = outN - 1
            first_ax = None
            for r_idx in range(rows):
                subplot_idx = r_idx * cols + c_idx + 1
                if r_idx >= outN:
                    ax = fig.add_subplot(rows, cols, subplot_idx)
                    ax.set_visible(False)
                    continue

                ax = fig.add_subplot(rows, cols, subplot_idx, sharex=first_ax)
                if first_ax is None:
                    first_ax = ax

                if r_idx == 0:
                    ax.set_title(it.layTxt, loc='left', fontsize=10, pad=10)

                n_lbl = get_lbl(r_idx, f'n:{r_idx + 1}')
                if c_idx == 0:
                    if rows == 1:
                        ylabel = f"t,a,e [{it.classNames[0]}]" if (
                            it.classNames is not None and len(
                                it.classNames) > 0
                        ) else 't,a,e'
                    elif rows < 6:
                        ylabel = f't,a,e [{n_lbl}]'
                    else:
                        ylabel = n_lbl
                    ax.set(ylabel=ylabel)
                elif rows > 1:
                    ax.set(ylabel=n_lbl)

                trg_r = it.trg[:, r_idx, 0]
                out_r = it.out[:, r_idx, 0]
                err_r = it.e[:, r_idx, 0]

                if it.style == "dot":
                    ax.plot(range(0, Q), trg_r, 'o',
                            color=it.trgCol, markersize=8)
                    ax.plot(range(0, Q), out_r, 'o',
                            color=it.outCol, markersize=6)
                else:
                    ax.plot(range(0, Q), trg_r, color=it.trgCol, linewidth=1,
                            linestyle=it.trgLineStyle)
                    ax.plot(range(0, Q), out_r, color=it.outCol, linewidth=1.5,
                            alpha=0.7, linestyle=it.outLineStyle)

                ax.bar(range(0, Q), np.abs(err_r),
                       width=0.5, color=it.eCol, alpha=0.5)
                ax.legend(['target (t)', 'output (a)',
                           f"error (e: {np.round(np.sum(err_r), 6)}) "],
                          loc="upper left", fontsize=8)

                if r_idx == last_row_in_col:
                    ax.set(xlabel='q')
                    ax.tick_params(labelbottom=True)

    plt.show()


class RegrGraphIt:

    def __init__(self, outTrg: list, layTxt: str = "lay",):
        self.outTrg = outTrg
        self.layTxt = layTxt


def regressGraph(its: list[RegrGraphIt], winTxt='win-head'):
    """
    MATLAB `plotregression`-style grid (rows = layers, cols = splits)

    `its` -> [ RegrGraphIt([[a, trg], ...], layTxt), ... ]
    """

    if len(its) == 0:
        return

    valid_its = [it for it in its if len(it.outTrg) > 0]
    if len(valid_its) == 0:
        return

    r = len(valid_its)
    c = len(valid_its[0].outTrg)
    fig, _ax = plt.subplots(nrows=r, ncols=c, sharey=True, sharex=True)
    fig.canvas.manager.set_window_title(winTxt)
    fig.suptitle(winTxt, x=fig.subplotpars.left, ha='left')
    fig.subplots_adjust(top=0.87, wspace=0.25)
    last_row = r - 1

    def draw(ax, out, trg, layTxt,
             txt, col, sx=False, sy=False, st=False):
        if sx:
            ax.set(xlabel='target (t)')
        if sy:
            ax.set(ylabel=f'a ({layTxt})')
        if st:
            ax.set_title(f"{txt} ({len(out)}) ",
                         loc='left', fontsize=10, pad=12)
        if len(trg) == 0:
            return

        # out
        ax.scatter(trg, out, facecolors='none', edgecolors='black')
        # match
        ax.plot([min(trg), max(trg)], [min(trg), max(trg)],
                color="black",
                linewidth=1, linestyle="--")

        # fit
        if len(trg) < 2 or np.allclose(trg, trg[0]):
            cor = np.nan
            t = 'fit: N/A'
        else:
            p = Polynomial.fit(trg, out, 1).convert()
            ax.plot(trg, p(trg), color=col, linewidth=1)
            cor = np.nan if np.allclose(
                out, out[0]) else np.corrcoef(trg, out)[0, 1]

            k_val = round(float(p.coef[1]), 3) if len(p.coef) > 1 else 0.0
            b_val = round(float(p.coef[0]), 3)
            signa = '-' if k_val < 0 else ''
            k_abs = abs(k_val)
            if b_val != 0:
                signb = '-' if b_val < 0 else '+'
                b_abs = abs(b_val)
                t = f'fit: a = {signa}{k_abs}*t {signb} {b_abs}'
            else:
                t = f'fit: a = {signa}{k_abs}*t'

        r_str = f'{round(float(cor), 6)}' if np.isfinite(cor) else 'NaN'
        ax.text(0.5, 0.01, f'R = {r_str}',
                fontsize=9,
                horizontalalignment='center',
                verticalalignment='bottom',
                transform=ax.transAxes)

        ax.text(1.03, 0.5, t, fontsize=9,
                rotation=90, verticalalignment="center",
                horizontalalignment='left',
                color=col, transform=ax.transAxes)
        #
        ax.legend(['out', 'a = t', 'fit'], loc="upper left")

    for i, it in enumerate(valid_its):

        if r == 1:
            ax = _ax
        else:
            ax = _ax[i]

        for j, ot in enumerate(it.outTrg):

            if c == 1:
                axx = ax
            else:
                axx = ax[j]

            col_title = (
                "train" if j == 0 else
                "full" if j == c - 1 else
                ("test" if j == 1 else "validation")
            )
            col_color = (
                "blue" if j == 0 else
                "#da3319" if j == c - 1 else
                ("green" if j == 1 else "orange")
            )

            # Flatten all output neurons & samples together
            # (MATLAB plotregression behavior)
            draw(axx, ot[0].flatten(), ot[1].flatten(), it.layTxt,
                 col_title,
                 col_color,
                 True if i == last_row else False,
                 True if j == 0 else False,
                 True if i == 0 else False)

    plt.show()


class ConfGraphIt:
    def __init__(self,
                 trg: ndarray,      # shape: (Q, num_classes, 1) one-hot
                 #                    shape: (Q, num_classes, 1) probabilities/scores
                 out: ndarray,
                 layTxt: str = "lay",
                 classNames: list[str] | None = None):
        self.trg = trg
        self.out = out
        self.layTxt = layTxt
        self.classNames = classNames


def confusionGraph(its: list[ConfGraphIt], winTxt='DNN: Confusion Matrix'):
    """
    MATLAB `plotconfusion`-style matrix grid (rows = pred,
      cols = trg, Σ = prec/rec/acc)

    `its` -> [ ConfGraphIt(trg, out, layTxt, classNames), ... ]
    """
    if len(its) == 0:
        return

    n = len(its)
    cols = min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, _ax = plt.subplots(nrows=rows, ncols=cols, squeeze=False)
    fig.canvas.manager.set_window_title(winTxt)
    fig.suptitle(winTxt, x=fig.subplotpars.left, ha='left')
    fig.subplots_adjust(top=0.88, wspace=0.35, hspace=0.35)

    for idx, it in enumerate(its):
        ax = _ax[idx // cols, idx % cols]
        Q, C, _ = it.trg.shape

        t_cls = np.argmax(it.trg[:, :, 0], axis=1)
        p_cls = np.argmax(it.out[:, :, 0], axis=1)

        # Build C x C confusion matrix (rows = predicted, cols = target,
        # matching MATLAB)
        cm = np.zeros((C, C), dtype=int)
        for t_i, p_i in zip(t_cls, p_cls):
            cm[p_i, t_i] += 1

        # Extended (C + 1) x (C + 1) grid for summary row/col
        grid_colors = np.zeros((C + 1, C + 1, 3))
        for r in range(C + 1):
            for c in range(C + 1):
                if r == C and c == C:
                    grid_colors[r, c] = [0.85, 0.88, 0.95]  # overall cell
                elif r == C or c == C:
                    grid_colors[r, c] = [0.92, 0.92, 0.92]  # summary row/col
                elif r == c:
                    grid_colors[r, c] = [0.72, 0.92, 0.75]  # correct (green)
                else:
                    grid_colors[r, c] = [0.96, 0.76, 0.76] if cm[r, c] > 0 \
                        else [0.98, 0.94, 0.94]

        ax.imshow(grid_colors, aspect='auto')

        # Cell annotations
        fsz = 7 if C > 12 else 8
        for r in range(C):
            row_sum = cm[r, :].sum()
            for c in range(C):
                cnt = cm[r, c]
                pct = (100.0 * cnt / Q) if Q > 0 else 0.0
                txt = f"{cnt}\n{pct:.1f}%" if C <= 12 else f"{cnt}"
                ax.text(c, r, txt, ha='center', va='center', fontsize=fsz,
                        fontweight='bold' if r == c else 'normal')

            # Right summary col: Precision
            prec = (100.0 * cm[r, r] / row_sum) if row_sum > 0 else 0.0
            ax.text(C, r, f"{prec:.1f}%\n{100 - prec:.1f}%" if C <= 12 else
                    f"{prec:.0f}%",
                    ha='center', va='center', fontsize=fsz, color='#1b5e20')

        for c in range(C):
            col_sum = cm[:, c].sum()
            rec = (100.0 * cm[c, c] / col_sum) if col_sum > 0 else 0.0
            ax.text(c, C, f"{rec:.1f}%\n{100 - rec:.1f}%" if C <= 12 else f"{rec:.0f}%",
                    ha='center', va='center', fontsize=fsz, color='#1b5e20')

        # Bottom-right cell: Overall Accuracy / Error
        tot_ok = np.trace(cm)
        fail = Q - tot_ok
        acc = (100.0 * tot_ok / Q) if Q > 0 else 0.0
        ax.text(C, C, f"{acc:.1f}%\n{100 - acc:.1f}%",
                ha='center', va='center', fontsize=fsz, fontweight='bold',
                color='#0d47a1')

        labels = it.classNames if it.classNames is not None \
            else [str(i) for i in range(C)]
        ax.set_xticks(range(C + 1))
        ax.set_yticks(range(C + 1))
        ax.set_xticklabels(labels + ['Σ'], fontsize=fsz)
        ax.set_yticklabels(labels + ['Σ'], fontsize=fsz)
        ax.set_xlabel('Target Class')
        ax.set_ylabel('Output Class')
        ax.set_title(f"{it.layTxt} (Q:{Q},ok:{tot_ok},fail:{fail},"
                     f"acc:{acc:.2f}%)", loc='left', fontsize=10)

    # Hide unused grid slots
    for idx in range(n, rows * cols):
        _ax[idx // cols, idx % cols].set_visible(False)

    plt.show()


def patternGraph(inp: ndarray,                  # shape: (Q, R, 1)
                 trg: ndarray,                  # shape: (Q, C, 1)
                 out: ndarray,                  # shape: (Q, C, 1)
                 imgShape: tuple[int, int] | None = None,
                 classNames: list[str] | None = None,
                 maxSamples: int = 25,
                 onlyErrors: bool = False,
                 winTxt: str = 'DNN: Pattern Recognition Samples'):
    """
    Sample predictions grid: 2D bitmap (`imgShape=(H, W)`) or 1D bar (`imgShape=None`)
    Title: `P:<pred> (<conf>%) | T:<target>` (green = match, red = error)
    """

    t_cls = np.argmax(trg[:, :, 0], axis=1)
    p_cls = np.argmax(out[:, :, 0], axis=1)
    conf = np.max(out[:, :, 0], axis=1) * 100.0

    tot = len(t_cls)
    tot_match = int(np.sum(t_cls == p_cls))
    tot_loss = tot - tot_match
    accuracy = (tot_match / tot * 100.0) if tot > 0 else 0.0

    indices = np.where(t_cls != p_cls)[
        0] if onlyErrors else np.arange(len(t_cls))
    if len(indices) == 0:
        print("[ patternGraph ]: 0 samples to display (no misclassifications found!)")
        return

    indices = indices[:maxSamples]
    n = len(indices)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))

    fig, _ax = plt.subplots(nrows=rows, ncols=cols, squeeze=False)
    fig.canvas.manager.set_window_title(winTxt)
    summary = f"{winTxt} ( maxSamples:{maxSamples}, onlyErrors:{onlyErrors} )"\
        f"\n[ tot: {tot}, match: {tot_match}, loss: "\
        f"{tot_loss}, acc: {accuracy:.2f}% ]"
    fig.suptitle(summary, x=fig.subplotpars.left, ha='left', fontsize=10)
    fig.subplots_adjust(top=0.85, hspace=0.55, wspace=0.3)

    for idx, q in enumerate(indices):
        ax = _ax[idx // cols, idx % cols]
        vec = inp[q, :, 0]
        if imgShape is not None:
            ax.imshow(vec.reshape(imgShape), cmap='gray_r',
                      interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.bar(range(len(vec)), vec, color='steelblue')
            ax.set_xticks([])
            if idx + cols >= n:
                ax.set_xlabel('inp-R', fontsize=8)

        t_lbl = classNames[t_cls[q]
                           ] if classNames is not None else str(t_cls[q])
        p_lbl = classNames[p_cls[q]
                           ] if classNames is not None else str(p_cls[q])
        ok = (t_cls[q] == p_cls[q])
        ax.set_title(f"P:{p_lbl} ({conf[q]:.0f}%) | T:{t_lbl}",
                     fontsize=8, color='green' if ok else 'red')

    for idx in range(n, rows * cols):
        _ax[idx // cols, idx % cols].set_visible(False)

    plt.show()
