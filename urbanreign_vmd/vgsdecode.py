"""vgsdecode.py - Urban Reign VGS texture decoder, adapted from decomp/tools/textures/vgs.py.
numpy only.  Vgs(bytes, offset) then textures(v) yields distinct textures with t['img'] RGBA."""
import struct
import numpy as np
U32 = lambda b, o: struct.unpack_from('<I', b, o)[0]
U64 = lambda b, o: struct.unpack_from('<Q', b, o)[0]
PSM = {0: 'CT32', 1: 'CT24', 2: 'CT16', 0xa: 'CT16S', 0x13: 'T8', 0x14: 'T4', 0x1b: 'T8H', 0x24: 'T4HL', 0x2c: 'T4HH'}
BPP = {0: 32, 1: 24, 2: 16, 0xa: 16, 0x13: 8, 0x14: 4, 0x1b: 8, 0x24: 4, 0x2c: 4}
def tex0(v):
    return dict(tbp=v & 0x3fff, tbw=v >> 14 & 63, psm=v >> 20 & 63, tw=1 << (v >> 26 & 15), th=1 << (v >> 30 & 15), tcc=v >> 34 & 1,
                tfx=v >> 35 & 3, cbp=v >> 37 & 0x3fff, cpsm=v >> 51 & 15, csm=v >> 55 & 1, csa=v >> 56 & 31, cld=v >> 61 & 7)

class Vgs:
    """VGS at offset o of b; all pointers in the file count from o."""
    def __init__(s, b, o=0, end=None):
        s.b = b = b[o:end]; s.used = []; s.warn = []
        s.ver, s.phdr, s.nptr, s.b3, s.ntex, s.nmat, s.nfont, s.ha = struct.unpack_from('<4B4H', b, 0)
        if s.ver != 3 or s.phdr != 8 or s.nptr not in (4, 5, 6): raise ValueError('not a VGS')
        s.ptr = struct.unpack_from('<%dI' % s.nptr, b, 12); s.use(0, 12 + 4 * s.nptr, 'header')
        s.uploads = []; s.materials = []; s.chains = []
        s.sets = [(s.ptr[0], s.ptr[1])] + ([(s.ptr[4], s.ptr[5])] if s.nptr == 6 else [])
        for k, (pt, pm) in enumerate(s.sets):
            for t in range(s.ntex):
                chain, alt, ntag, base = struct.unpack_from('<IIHH', b, pt + 12 * t); s.use(pt + 12 * t, 12, 'textable')
                s.chains.append((k, t, 0, chain, alt, ntag, base)); s.item = 0; s.chain(chain, k, t, 0, ntag); a = 1
                while alt:
                    nx = U32(b, alt + 4)
                    if U32(b, alt) != 0x60000000: s.warn.append('chain link %x' % alt)
                    if nx: s.chains.append((k, t, a, alt + 16, nx, 0, 0)); s.chain(alt + 16, k, t, a, None); a += 1
                    alt = nx
                if s.item != ntag: s.warn.append('slot %d: %d items, header says %d' % (t, s.item, ntag))
            for m in range(s.nmat):
                p = U32(b, pm + 4 * m); s.use(pm + 4 * m, 4, 'mattable'); s.material(p, k, m)
        s.fonts = []
        for i in range(s.nfont):
            p, x = struct.unpack_from('<II', b, s.ptr[2] + 8 * i); s.use(s.ptr[2] + 8 * i, 8, 'fonttable'); s.fonts.append((p, x))
    def use(s, o, n, what):
        if o + n > len(s.b): s.warn.append('%s past end %x+%x' % (what, o, n))
        s.used.append((o, o + n, what))
    def chain(s, o, k, t, a, ntag):
        o0 = o
        while U32(s.b, o) == 0x50000000: s.upload(U32(s.b, o + 4), k, t, a, s.item); s.item += 1; o += 16
        if U32(s.b, o) != 0x60000000: s.warn.append('chain end %x' % U32(s.b, o))
        s.use(o0, o + 16 - o0, 'chain')
    def upload(s, o, k, t, a, n):
        b = s.b; j = 0
        while 1:
            h = struct.unpack_from('<4I', b, o); bb, pos, reg, dr = (U64(b, o + 0x20 + 16 * i) for i in range(4)); s.use(o, 0x80, 'uphead')
            if h[0] != 0x10000006 or h[1] or (U64(b, o + 0x10) & 0x7fff, b[o + 0x18]) != (4, 14) or [b[o + x] for x in (0x28, 0x38, 0x48, 0x58)] != [80, 81, 82, 83]: s.warn.append('upload head %x %r' % (o, h))
            spans = []; q = o + 0x60; ext = h[3]
            while 1:
                gt, tg, ad = U64(b, q), U32(b, q + 16), U32(b, q + 20); spans.append((ad, (tg & 0xffff) * 16))
                if tg >> 28 != 3 or gt & 0x7fff != tg & 0xffff or gt >> 58 & 3 != 2: s.warn.append('image tag %x' % q)
                eop = gt >> 15 & 1; q += 0x20
                if not ext: break
                ext -= 1; s.use(q, 48, 'upext')
                if U32(b, q) != 0x10000001: s.warn.append('ext tag %x' % q)
                q += 16
            u = dict(set=k, tex=t, alt=a, n=n, j=j, off=o, dbp=bb >> 32 & 0x3fff, dbw=bb >> 48 & 63, psm=bb >> 56 & 63, sbp=bb & 0x3fff, x=pos >> 32 & 0x7ff, y=pos >> 48 & 0x7ff,
                     w=reg & 0xfff, h=reg >> 32 & 0xfff, blocks=h[2], spans=spans, next=h[3])
            for ad, z in spans: s.use(ad, z, 'image')
            u['size'] = sum(z for _, z in spans); s.uploads.append(u); j += 1
            if u['size'] != (u['w'] * u['h'] * BPP.get(u['psm'], 0) // 8 + 15) // 16 * 16: s.warn.append('image size %x %d' % (o, u['size']))
            if eop:
                if U32(b, q) != 0x60000000: s.warn.append('no RET after upload %x' % q)
                s.use(q, 16, 'ret'); break
            o = q
            if j > 64: s.warn.append('runaway'); break
    def data(s, u): return b''.join(s.b[a:a + z] for a, z in u['spans'])
    def material(s, p, k, m):
        n, o = p & 15, p & ~15; g = struct.unpack_from('<IIHBBHH', s.b, o); s.use(o, 16 + 16 * n, 'material')
        r = [(U64(s.b, o + 24 + 16 * i), U64(s.b, o + 16 + 16 * i)) for i in range(n)]
        d = dict(set=k, mat=m, off=o, tag=g[0:2], tex=g[2] >> 8, b10=g[3], alt=g[4] >> 4, b11lo=g[4] & 15, w=g[5], h=g[6], regs=r)
        if g[0] & 0x7fff != n or g[2] & 255 != 14: s.warn.append('material tag %x %r' % (o, g))
        for a, v in r:
            if a in (6, 7): d['tex0'] = tex0(v); d['tex0raw'] = v; d['ctx'] = a - 5
            if a in (8, 9): d['clamp'] = v
        s.materials.append(d)

_B32 = np.array([[0,1,4,5,16,17,20,21],[2,3,6,7,18,19,22,23],[8,9,12,13,24,25,28,29],[10,11,14,15,26,27,30,31]])
_B4 = np.array([[0,2,8,10],[1,3,9,11],[4,6,12,14],[5,7,13,15],[16,18,24,26],[17,19,25,27],[20,22,28,30],[21,23,29,31]])
_C32 = np.vstack([np.array([[0,1,4,5,8,9,12,13],[2,3,6,7,10,11,14,15]]) + 16*i for i in range(4)])
def _col(r0, r1, n):
    sw = lambda r: r.reshape(-1, 2, 4)[:, ::-1].reshape(-1)
    c0 = np.array([r0, r1, sw(r0) + 1, sw(r1) + 1]); c1 = np.array([sw(r0), sw(r1), r0 + 1, r1 + 1]) + n
    return np.vstack([c0, c1, c0 + 2*n, c1 + 2*n])
_r8 = np.array([0,4,16,20,32,36,48,52]); _r8 = np.concatenate([_r8, _r8 + 2]); _C8 = _col(_r8, _r8 + 8, 64)
_r4 = np.array([0,8,32,40,64,72,96,104]); _r4 = np.concatenate([_r4 + 2*i for i in range(4)]); _C4 = _col(_r4, _r4 + 16, 128)
_FMT = {32: (64, 32, 8, 8, _B32, _C32, 64), 8: (128, 64, 16, 16, _B32, _C8, 256), 4: (128, 128, 32, 16, _B4, _C4, 512)}
_ac = {}
def gs_addr(bpp, w, h, bw):
    """Pixel address (in units of that format) of every texel; bw = TBW/DBW."""
    k = bpp, w, h, bw
    if k not in _ac:
        pw, ph, kw, kh, bt, ct, per = _FMT[bpp]; y, x = np.mgrid[0:h, 0:w]
        page = (y // ph) * max(1, bw * 64 // pw) + x // pw
        if len(_ac) > 60: _ac.clear()
        _ac[k] = page * per * 32 + bt[y % ph // kh, x % pw // kw] * per + ct[y % kh, x % kw]
    return _ac[k]
FULL = {0: 32, 1: 32, 0x13: 8, 0x14: 4}; HIGH = {0x1b: (8, 24), 0x24: (4, 24), 0x2c: (4, 28)}
def linear(d, w, h, bpp):
    d = d.ljust((w * h * bpp + 7) // 8, b'\0')
    if bpp == 8: return np.frombuffer(d, np.uint8, w * h).reshape(h, w)
    b = np.frombuffer(d, np.uint8, (w * h + 1) // 2); return np.stack([b & 15, b >> 4], 1).reshape(-1)[:w * h].reshape(h, w)
class Vram:
    """GS local memory, addressed in blocks from `base` (4 MB, wraps)."""
    def __init__(s): s.m = np.zeros(1 << 20, '<u4'); s.k = np.zeros(1 << 20, '<u4'); s.touched = []
    def clear(s):
        for a in s.touched: s.m[a] = 0; s.k[a] = 0
        s.touched = []
    def put(s, psm, bp, bw, w, h, d, x=0, y=0):
        if psm in HIGH or psm == 0:
            a = (gs_addr(32, x + w, y + h, bw)[y:, x:] + bp * 64) & 0xfffff; s.touched.append(a)
            if psm == 0: s.m[a] = np.frombuffer(d, '<u4', w * h).reshape(h, w); s.k[a] = 0xffffffff
            else:
                b, sh = HIGH[psm]; mk = ((1 << b) - 1) << sh; keep = 0xffffffff ^ mk
                s.m[a] = s.m[a] & np.uint32(keep) | linear(d, w, h, b).astype(np.uint32) << sh; s.k[a] |= np.uint32(mk)
        else:
            b = FULL[psm]; a = (gs_addr(b, x + w, y + h, bw)[y:, x:] + bp * (2048 // b)) & ((1 << 25) // b - 1); v = linear(d, w, h, b); s.touched.append(a // (32 // b))
            if b == 8: s.m.view(np.uint8)[a] = v; s.k.view(np.uint8)[a] = 255
            else:
                m, k = s.m.view(np.uint8), s.k.view(np.uint8)
                for o in (0, 1):
                    q = (a & 1) == o; m[a[q] >> 1] = m[a[q] >> 1] & (0xf0, 0x0f)[o] | v[q] << 4 * o; k[a[q] >> 1] |= (0x0f, 0xf0)[o]
    def get(s, psm, bp, bw, w, h):
        """(texel values, number of texels never uploaded)"""
        if psm in HIGH or psm == 0:
            a = (gs_addr(32, w, h, bw) + bp * 64) & 0xfffff
            if psm == 0: return s.m[a], int((s.k[a] == 0).sum())
            b, sh = HIGH[psm]; f = (1 << b) - 1; return (s.m[a] >> sh & f).astype(np.uint8), int((s.k[a] >> sh & f == 0).sum())
        b = FULL[psm]; a = (gs_addr(b, w, h, bw) + bp * (2048 // b)) & ((1 << 25) // b - 1); m, k = s.m.view(np.uint8), s.k.view(np.uint8)
        if b == 8: return m[a], int((k[a] == 0).sum())
        f = lambda z: np.where(a & 1, z[a >> 1] >> 4, z[a >> 1] & 15).astype(np.uint8); return f(m), int((f(k) == 0).sum())
def rgba(v):
    p = np.ascontiguousarray(v).astype('<u4').view(np.uint8).reshape(v.shape + (4,)).copy(); p[..., 3] = np.minimum((p[..., 3].astype(np.uint16) * 255 + 64) // 128, 255); return p
def clut(vr, t):
    """Palette in index order. CSM1: T8 = 16x16 with 8-15 and 16-23 of every 32 swapped, T4 = 8x2 (CSA picks one inside the 16x16)."""
    if BPP[t['psm']] == 8:
        v, miss = vr.get(0, t['cbp'], 1, 16, 16); i = np.arange(256); return rgba(v.reshape(-1)[(i & ~0x18) | (i & 8) << 1 | (i & 16) >> 1]), miss
    c = t['csa']; x, y = (c & 1) * 8, (c >> 1) * 2
    v, miss = vr.get(0, t['cbp'], 1, x + 8, y + 2); return rgba(v[y:, x:].reshape(-1)), miss

def groups(v, k=0):
    """{(slot, chain, item): [uploads]}: one item = image, mip levels, palette."""
    g = {}
    for u in v.uploads:
        if u['set'] == k: g.setdefault((u['tex'], u['alt'], u['n']), []).append(u)
    return g
def textures(v, k=0, vr=None, pixels=True):
    """Distinct textures of a VGS: groups the materials of set k by what they sample. Yields dicts, image in t['img'] (RGBA)."""
    vr = vr or Vram(); g = groups(v, k); seen = {}
    for m in v.materials:
        if m['set'] != k or 'tex0' not in m: continue
        t = m['tex0']; r = dict(m['regs']); mt = r.get(0x34, r.get(0x35)); key = m['tex'], m['alt'], m['b10'], m['tex0raw'], m['w'], m['h'], mt
        seen.setdefault(key, []).append(m)
    whole = any(m['tex0']['psm'] in HIGH or BPP[m['tex0']['psm']] < 16 and not any(u['dbp'] <= m['tex0']['cbp'] < u['dbp'] + max(1, u['blocks'])
                for u in g.get((m['tex'], m['alt'], m['b10']), [])) for ms in seen.values() for m in ms)
    if whole and pixels:
        for us in g.values():
            for u in us: vr.put(u['psm'], u['dbp'], u['dbw'], u['w'], u['h'], v.data(u))
    for key, ms in sorted(seen.items(), key=lambda q: q[0][:3]):
        m = ms[0]; t = m['tex0']; us = g.get(key[:1] + (m['alt'], m['b10']), []); r = dict(m['regs']); d = dict(slot=m['tex'], chain=m['alt'], item=m['b10'], w=m['w'], h=m['h'], t=t, mats=[x['mat'] for x in ms], ups=us, regs=r, mips=[])
        d['stored'] = all(a + z <= len(v.b) for u in us for a, z in u['spans']) and t['psm'] != 1 and not (len(us) == 1 and us[0]['spans'][0][0] == v.ptr[0])
        t1 = r.get(0x14, r.get(0x15, 0)); d['mxl'] = t1 >> 2 & 7; mt = key[6]
        if pixels and d['stored'] and us:
            if not whole:
                vr.clear()
                for u in us: vr.put(u['psm'], u['dbp'], u['dbw'], u['w'], u['h'], v.data(u))
            pal, pm = clut(vr, t) if BPP[t['psm']] < 16 else (None, 0)
            def grab(bp, bw, w, h):
                x, miss = vr.get(t['psm'], bp, bw, w, h); return (pal[x] if pal is not None else rgba(x)), miss
            d['img'], d['miss'] = grab(t['tbp'], t['tbw'], m['w'], m['h']); d['palmiss'] = pm; d['pal'] = pal
            for l in range(d['mxl'] if mt is not None else 0):
                w = mt >> 20 * l; im, ms_ = grab(w & 0x3fff, w >> 14 & 63, max(1, m['w'] >> l + 1), max(1, m['h'] >> l + 1)); d['mips'].append(im); d['miss'] += ms_
        yield d
    vr.clear()
