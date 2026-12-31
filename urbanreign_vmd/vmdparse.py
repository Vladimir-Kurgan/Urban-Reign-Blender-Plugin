"""vmdparse.py - Urban Reign VMD reader, adapted from decomp/tools/models/vmd.py
(Namco, PS2, SLUS-21209). Format docs: decomp/docs/models.md. Pure numpy; runs in Blender.

  v = Vmd(bytes)     header, bones, nodes, shapes, draw functions, command lists
  v.bind()           bone -> model matrices (bind pose, VMD space: metres, Y up, -X facing)
  v.meshes()         one dict per node/shape/draw state: pos nrm uv color joints weights tri
  v.textures()       {material pointer: RGBA image}; v.blends()  {pointer: GS ALPHA}
"""
import struct, math
import numpy as np
u16 = lambda b, o: struct.unpack_from('<H', b, o)[0]
u32 = lambda b, o: struct.unpack_from('<I', b, o)[0]
fl = lambda b, o, n: struct.unpack_from('<%df' % n, b, o)
OPS = ['END', 'StSh', 'Strp', 'Tex', 'StEd', 'PreS', 'Cull', 'Mate', 'SknS', 'UVSh']
CALC = {0: ('END', 4), 1: ('NODE', 8), 2: ('PORTALS', 8), 3: ('LOCAL_MTX', 8), 4: ('BONE_MTX', 4), 5: ('SCRIPT', 8), 6: ('STORE_WORLD', 8),
        7: ('STORE_LIGHT', 8), 8: ('STORE_HALFWAY', 8), 9: ('STORE_VIEW_ROT', 8), 10: ('STORE_ALPHA', 8), 11: ('CLOTH', 12), 12: ('VIS_FLAGS', 8)}
DRAW = {0: ('END', 4), 1: ('NODE', 8), 2: ('TEX_UPLOAD_FLIP', 12), 3: ('TEX_UPLOAD', 8), 4: ('ALPHA', 8), 5: ('FLAGS', 4), 6: ('WORLD_MTX', 8),
        7: ('PALETTE', 36), 8: ('LIGHT_MTX', 8), 9: ('HALFWAY', 8), 10: ('VIEW_ROT', 8), 11: ('SHAPE', 8), 12: ('FLUSH', 4), 13: ('PASS', 4), 14: ('PASS_END', 4), 15: ('?', 8)}
BONE_TYPE = {0: 'joint', 1: 'object', 3: 'face', 4: 'rot', 5: 'prot', 6: 'type6', 7: 'aim', 8: 'type8', 9: 'slerp', 10: 'type10', 11: 'swing', 12: 'hit_s', 13: 'hit_p', 14: 'empty'}


def rot(r):
    """Rz*Ry*Rx, angles in turns (game: 0x101628)"""
    cx, cy, cz = [math.cos(2 * math.pi * t) for t in r]; sx, sy, sz = [math.sin(2 * math.pi * t) for t in r]
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


class Vmd:
    def __init__(s, b):
        s.b = b; s.cov = []; s.warn = []; s.chains = {}; s.shapes = {}
        if b[0] != 9: raise ValueError('not a VMD')
        s.nptr, s.nnode, s.nbone = u16(b, 2), u16(b, 8), u16(b, 10); s.kind = tuple(b[4:8]); base = b[1] + 4
        s.data_size = u32(b, 12); s.ptr = struct.unpack_from('<%dI' % s.nptr, b, base); s.use(0, base + 4 * s.nptr, 'header')
        s.o_bone, s.o_tex, s.o_mtx, s.o_calc, s.o_draw, s.o_ext = s.ptr[:6]
        s.read_bones(); s.nodes = [s.read_node(o) for o in s.ptr[6:6 + s.nnode]]
        s.date = None
        names = [u32(b, s.o_bone + 64 * i + 44) for i in range(s.nbone)] if s.o_bone else []; o = min([x for x in names if x] or [len(b)]) - 8
        if s.date is None and o > s.o_tex and 1 <= b[o] <= 31 and 1 <= b[o + 1] <= 12 and 2000 <= u16(b, o + 2) < 2010 and b[o + 6] < 24 and b[o + 7] == 0:
            s.date = '%04d-%02d-%02d %02d:%02d:%02d' % (u16(b, o + 2), b[o + 1], b[o], b[o + 6], b[o + 5], b[o + 4]); s.use(o, 8, 'build date')
        s.calc = s.read_calc(); s.draw = s.read_draw(); s.ext = s.read_ext(); s.date = s.date or (s.ext[0]['date'] if s.ext and s.ext[0]['tag'] == 'STAMP' else None); s.vgs = None
    def use(s, o, n, l):
        if o < 0 or o + n > len(s.b): s.warn.append('%s past end %#x+%#x' % (l, o, n))
        s.cov.append((o, o + n, l))
    # ---- skeleton
    def read_bones(s):
        s.bones = []; b = s.b
        if not s.o_bone: return
        s.use(s.o_bone, 64 * s.nbone, 'bones')
        for i in range(s.nbone):
            o = s.o_bone + 64 * i; f = fl(b, o, 11); n = u32(b, o + 44); name = ''
            if n: e = b.index(b'\0', n); s.use(n, e + 1 - n, 'bone names'); name = b[n:e].decode('shift-jis', 'replace')
            s.bones.append(dict(i=i, name=name, rot=f[0:3], pos=f[4:7], orient=f[8:11], par=b[o + 48:o + 59], src2=b[o + 59], src=b[o + 60], parent=b[o + 61], id=b[o + 62], type=b[o + 63]))
    def bind(s):
        """bone -> model matrices. local = T(pos) * R(orient) * R(rot)."""
        W = []
        for x in s.bones:
            J = rot(x['orient']); p = x['parent']; par = W[p] if p < x['i'] else np.eye(4); L = np.eye(4); L[:3, 3] = x['pos']
            if x['type'] in (11, 12, 13, 14): L[:3, :3] = J
            elif x['type'] == 7 and x['src'] < x['i']:
                d = (par[:3, :3] @ J).T @ (W[x['src']][:3, 3] - (par @ np.append(x['pos'], 1))[:3])
                L[:3, :3] = J @ rot((0, math.atan2(-d[2], math.hypot(d[0], d[1])) / 2 / math.pi, math.atan2(d[1], d[0]) / 2 / math.pi))
            else: L[:3, :3] = J @ rot(x['rot'])
            W.append(par @ L)
        s.bone_state = {}
        for d in s.ext:
            if d['tag'] != 'OBJ2': continue
            tr = lambda e: np.vstack([np.column_stack([rot(e['rot']), e['pos']]), [0, 0, 0, 1]]); O = {}; ob = d['objects']
            def world(i):
                if i not in O: O[i] = (world(ob[i]['parent']) if ob[i]['parent'] >= 0 else np.eye(4)) @ tr(ob[i])
                return O[i]
            for i, e in enumerate(ob):
                for k, st in enumerate(e['states']):
                    for r in st: s.bone_state[r['bone']] = k; W[r['bone']] = (world(i) if r['parent'] == 255 else W[r['parent']]) @ tr(r)
        return W
    # ---- nodes and shapes
    def read_node(s, o):
        b = s.b; t, n, m, k = b[o:o + 4]; r = dict(off=o, type=t, n=n, passes=m, k=k, shapes=[], palette=None)
        if t == 0: r['mtx'] = u32(b, o + 4); p = o + 8
        elif t == 1: r['palette'] = list(b[o + 4:o + 4 + k]); r['mtx'] = u32(b, o + 36); p = o + 40
        elif t == 2:
            r['mtx'] = u32(b, o + 4); s.use(r['mtx'], 64, 'matrices'); p = o + 16
            r['tex'] = [struct.unpack_from('<iI', b, p + 8 * i) for i in range(n)]; p += 8 * n
            r['loc'] = [fl(b, u32(b, p + 4 * i), 8) for i in range(m)]
            for i in range(m): s.use(u32(b, p + 4 * i), 32, 'locators')
            s.use(o, p + 4 * m - o, 'nodes'); return r
        else: s.warn.append('node type %d' % t); return r
        if r['mtx']: s.use(r['mtx'], 64, 'matrices')
        r['shapes'] = [u32(b, p + 4 * i) for i in range(n)]; s.use(o, p + 4 * n - o, 'nodes')
        for x in r['shapes']:
            if x not in s.shapes: s.use(x, 8, 'shapes'); s.shapes[x] = dict(off=x, flags=u32(b, x), fn=u32(b, x + 4), cmds=s.read_fn(u32(b, x + 4)))
        return r
    def read_fn(s, o):
        b = s.b; out = []; o0 = o; rigid = 1
        while b[o]:
            op, z = b[o], b[o + 1]
            if op > 9 or z < 4: s.warn.append('draw function op %d at %#x' % (op, o)); break
            c = dict(off=o, op=op, name=OPS[op], size=z, p0=b[o + 2], p1=b[o + 3])
            if op == 1: rigid = not b[o + 2] & 0x40
            if op == 2: c['ptr'] = u32(b, o + 4); c['qwc'] = u16(b, o + 2); s.use(c['ptr'], 16 * c['qwc'], 'geometry'); s.use(c['ptr'] - 16, 16, 'bounding spheres')
            if op == 5:
                c['ptr'] = u32(b, o + 4)
                for i, (a, q, _, _) in enumerate(s.read_chain(c['ptr'])):
                    if a: s.use(a, 16 * q, 'geometry'); rigid and s.use(a - 16, 16, 'bounding spheres')
            out.append(c); o += z
        s.use(o0, o + 4 - o0, 'draw functions'); return out
    def read_chain(s, o):
        if o in s.chains: return s.chains[o]
        b = s.b; o0 = o; out = []
        while 1:
            t, a, w0, w1 = struct.unpack_from('<4I', b, o); k = t >> 28 & 7
            if k in (3, 5): out.append((a, t & 0xffff, w0, w1))
            elif k in (0, 1): out.append((None, t & 0xffff, w0, w1)); o += 16 * (t & 0xffff)
            elif k == 6: break
            else: s.warn.append('dma tag %#x' % o); break
            o += 16
        s.use(o0, o + 16 - o0, 'dma chains'); s.chains[o0] = out; return out
    # ---- command lists
    def read_calc(s):
        b = s.b; o = o0 = s.o_calc; out = []; size = {3: 64, 6: 64, 7: 64, 8: 16, 9: 48}
        while 1:
            op = b[o]
            if op not in CALC: s.warn.append('calc op %d at %#x' % (op, o)); break
            n = CALC[op][1]; c = dict(op=op, name=CALC[op][0], p=tuple(b[o + 1:o + 4]), a=[u32(b, o + 4 + 4 * i) for i in range(n // 4 - 1)]); a = c['a'][0] if c['a'] else 0
            if op in size and a: s.use(a, size[op], 'matrices')
            if op == 2 and a: k = u16(b, a + 2); s.use(a, 8 + 4 * k, 'occlusion portals'); s.use(u32(b, a + 4), 64 * k, 'occlusion portals'); c['count'] = k
            if op == 12 and a: s.use(a, 4 + u32(b, a), 'visibility flags'); c['count'] = u32(b, a)
            if op == 5: c['script'] = s.read_script(a)
            out.append(c); o += n
            if op == 0: break
        s.use(o0, o - o0, 'calc list'); return out
    def read_script(s, o):
        b = s.b; o0 = o; out = []; fix = {0: 16, 1: 16, 3: 32, 4: 16, 5: 16, 6: 16, 7: 64, 9: 64, 10: 48, 11: 48, 12: 32, 13: 16, 15: 16, 16: 80, 17: 16, 18: 32}
        while 1:
            op = b[o]; n = fix.get(op) or {2: 80 if b[o + 2] else 32, 8: (b[o + 2] or 1) * 64 + 16, 19: b[o + 3] * 16 + 16}.get(op)
            if not n: s.warn.append('script op %d at %#x' % (op, o)); break
            out.append((op, b[o:o + n])); o += n
            if op == 18: s.use(u32(b, o - n + 4), 0xF0, 'emitters (script op 18)')
            if op == 0: break
        s.use(o0, o - o0, 'scripts'); return out
    def read_draw(s):
        b = s.b; o = o0 = s.o_draw; out = []; size = {4: 4, 6: 64, 8: 64, 9: 16, 10: 48}; fns = {x['fn']: x for x in s.shapes.values()}
        while 1:
            op = b[o]
            if op not in DRAW: s.warn.append('draw op %d at %#x' % (op, o)); break
            n = DRAW[op][1]; c = dict(op=op, name=DRAW[op][0], p=tuple(b[o + 1:o + 4]), a=[u32(b, o + 4 + 4 * i) for i in range(n // 4 - 1)])
            if op == 7: c['palette'] = list(b[o + 4:o + 4 + b[o + 1]])
            if op == 2: s.read_chain(c['a'][0]); s.read_chain(c['a'][1])
            if op == 3: s.read_chain(c['a'][0])
            if op in size: s.use(c['a'][0], size[op], 'matrices')
            if op == 11 and c['a'][0] not in fns: s.warn.append('draw list shape %#x not in a node' % c['a'][0]); s.read_fn(c['a'][0])
            out.append(c); o += n
            if op == 0: break
        s.use(o0, o - o0, 'draw list'); return out
    # ---- extensions
    def read_ext(s):
        b = s.b; o = s.o_ext; out = []
        if not o: return out
        if 1 <= b[o] <= 31 and 1 <= b[o + 1] <= 12 and 1970 <= u16(b, o + 2) < 2039:
            s.use(o, 40, 'author stamp'); s.use(o - 8, 8, 'build date')
            return [dict(tag='STAMP', off=o, date='%04d-%02d-%02d %02d:%02d:%02d' % (u16(b, o + 2), b[o + 1], b[o], b[o + 6], b[o + 5], b[o + 4]), user=b[o + 8:o + 16].split(b'\0')[0].decode('latin1'))]
        while o:
            t = b[o:o + 4].decode('latin1'); d = dict(tag=t, off=o, next=u32(b, o + 4)); s.use(o, 8, 'ext ' + t); f = getattr(s, 'ext_' + t, None)
            if f: f(o, d)
            else: s.warn.append('extension ' + t)
            out.append(d); o = d['next']
        return out
    def ext_EXBN(s, o, d):
        b = s.b; nb, ng = b[o + 8], b[o + 9]; pg, pl, pp = struct.unpack_from('<3I', b, o + 12); s.use(o + 8, 16, 'ext EXBN')
        d['groups'] = [dict(kind=b[q], key=u16(b, q + 2), first=b[q + 4], count=b[q + 5]) for q in (o + pg + 8 * i for i in range(ng))]
        d['bones'] = list(b[o + pl:o + pl + nb]); d['parents'] = list(b[o + pp:o + pp + nb]); d['nbone'] = nb
        s.use(o + pg, 8 * ng, 'ext EXBN'); s.use(o + pl, nb, 'ext EXBN'); s.use(o + pp, nb, 'ext EXBN')
    def ext_OBJ2(s, o, d):
        b = s.b; n = b[o + 8]; s.use(o + 8, 4 + 4 * n, 'ext OBJ2'); d['objects'] = []
        for i in range(n):
            q = o + u32(b, o + 12 + 4 * i); ns, nx = b[q + 6], b[q + 7]; s.use(q, 56 + 4 * ns, 'ext OBJ2')
            e = dict(index=u16(b, q), type=b[q + 4], b5=b[q + 5], flags=u16(b, q + 8), h10=b[q + 10:q + 16].hex(), parent=struct.unpack_from('<h', b, q + 16)[0], hasdep=u16(b, q + 18), pos=fl(b, q + 20, 3), rot=fl(b, q + 32, 3), boxes=[], states=[])
            if nx:
                p = o + u32(b, q + 52); s.use(p, 32 * nx, 'ext OBJ2'); e['boxes'] = [fl(b, p + 32 * j, 8) for j in range(nx)]
            for j in range(ns):
                p = o + u32(b, q + 56 + 4 * j); m = b[p]; s.use(p, 4 + 4 * m, 'ext OBJ2'); st = []
                for k in range(m):
                    r = o + u32(b, p + 4 + 4 * k); ks = b[r + 33]; s.use(r, 64 + 16 * ks, 'ext OBJ2')
                    st.append(dict(b0=b[r], bone=b[r + 1], parent=b[r + 2], b3=b[r + 3:r + 8].hex(), pos=fl(b, r + 8, 3), rot=fl(b, r + 20, 3), flags=b[r + 32], h34=b[r + 34:r + 64].hex(), spheres=[fl(b, r + 64 + 16 * z, 4) for z in range(ks)]))
                e['states'].append(st)
            d['objects'].append(e)
    def ext_CLTH(s, o, d):
        b = s.b; n = b[o + 8]; t = u32(b, o + 12); s.use(o + 8, 8, 'ext CLTH'); s.use(o + t, 64 * n, 'ext CLTH'); d['cloths'] = []
        for i in range(n):
            q = o + t + 64 * i; P = struct.unpack_from('<5I', b, q + 44); par = u32(b, q + 12); nt, nd = u16(b, q + 36), u16(b, q + 38)
            e = dict(b0=b[q], nu=b[q + 1], nv=b[q + 2], sphere=fl(b, q + 16, 4), n32=u16(b, q + 32), points=u16(b, q + 34), P=P); np_ = e['points']
            if par: s.use(o + par, 64, 'ext CLTH')
            s.use(o + P[0], 48 * np_, 'ext CLTH'); s.use(o + P[1], P[2] - P[1], 'ext CLTH'); s.use(o + P[2], 16 * nt, 'ext CLTH'); s.use(o + P[3], 16 * nd, 'ext CLTH')
            for j in range(nd):
                r = struct.unpack_from('<4I', b, o + P[3] + 16 * j); p = o + r[3]; p0 = p
                while u32(b, p) >> 28 & 7 != 6:
                    k = u32(b, p) >> 28 & 7
                    if k == 3: s.use(o + u32(b, p + 4), 16 * (u32(b, p) & 0xffff), 'ext CLTH')
                    p += 16
                s.use(p0, p + 16 - p0, 'ext CLTH')
            d['cloths'].append(e)
    # ---- geometry
    def block(s, a, q, soft):
        """one VIF block = one GIF packet = one triangle strip run"""
        b = s.b; m = np.zeros((1024, 4), np.uint32); o = a; e = a + 16 * q; cl = 1
        while o + 4 <= e:
            im, n, c = struct.unpack_from('<HBB', b, o); c &= 0x7f; o += 4
            if c == 1: cl = im & 255
            elif c >= 0x60:
                n = n or 256; w = (c >> 2 & 3) + 1; x = np.frombuffer(b, '<u4', n * w, o).reshape(n, w); ad = (im & 0x3ff) + np.arange(n) * cl; o += 4 * n * w
                if w == 1: m[ad] = x
                else: m[ad, :w] = x
            elif c: raise ValueError('vif %02x at %#x' % (c, o - 4))
        f = m.view(np.float32); n = int(m[0, 0] & 0x7fff); r = dict(off=a, n=n, prim=int(m[0, 1] >> 15 & 0x7ff))
        if not soft:
            v = f[1:1 + 4 * n].reshape(n, 4, 4); w = m[1:1 + 4 * n, 3].reshape(n, 4)[:, 2]
            r.update(uv=v[:, 0, :2].copy(), color=v[:, 1].copy(), pos=v[:, 2, :3].copy(), nrm=v[:, 3, :3].copy(), skip=(w & 0x8000) != 0, fog=(w >> 4 & 255).astype(np.uint8)); return r
        k = 0; p = 1; I = []; uv = np.zeros((n, 2), 'f4'); col = np.zeros((n, 4), 'f4'); skip = np.zeros(n, bool)
        for i in range(n):
            l = []
            while 1:
                w = int(m[p + 1, 3]); l.append(((w & 0x3ff) >> 2, f[p].copy(), f[p + 1, :3].copy())); p += 2
                if w & 0x8000: break
            uv[i] = f[p, :2]; skip[i] = m[p, 3] != 0; col[i] = f[p + 1]; p += 2; I.append(l)
        r.update(inf=I, uv=uv, color=col, skip=skip); return r
    def shape_of_fn(s): return {x['fn']: x for x in s.shapes.values()}
    def strips(s, shape):
        """(block address, qwc, state) of a shape. state: soft, shader, tex (material pointer) and mate"""
        soft = shader = 0; tex = mate = None; seen = set()
        for c in shape['cmds']:
            if c['op'] == 1: shader = c['p0']; soft = shader >> 6 & 1
            elif c['op'] == 3: tex = u32(s.b, c['off'] + 4)
            elif c['op'] == 7: mate = c['off']
            elif c['op'] in (2, 5):
                for a, q in ([(c['ptr'], c['qwc'])] if c['op'] == 2 else [(x[0], x[1]) for x in s.chains[c['ptr']] if x[0]]):
                    if a not in seen: seen.add(a); yield a, q, dict(soft=soft, shader=shader, tex=tex, mate=mate)
    def meshes(s):
        """one dict per node/shape/draw state: pos nrm uv color joints weights tri in model space, bind pose."""
        W = s.bind(); I4 = np.eye(4)
        drawable = [i for i, x in enumerate(s.nodes) if x['type'] != 2]
        nloc = {}; cur = None
        for c in s.calc:
            if c['op'] == 1: cur = drawable[len(nloc)]; nloc[cur] = []
            elif c['op'] in (3, 4) and cur is not None: nloc[cur].append(c)
        s.agree = [0, 0]
        for ni, nd in enumerate(s.nodes):
            M = I4; rb = -1
            for c in nloc.get(ni, []):
                if c['op'] == 3: M = M @ np.array(fl(s.b, c['a'][0], 16)).reshape(4, 4).T
                elif c['p'][0] < len(W): rb = c['p'][0]; M = W[rb]
            for so in nd['shapes']:
                groups = {}
                for a, q, st in s.strips(s.shapes[so]): groups.setdefault((st['soft'], st['shader'], st['tex'], st['mate']), []).append(a and (a, q))
                for (soft, shader, tex, mate), bl in groups.items():
                    P = []; N = []; UV = []; C = []; J = []; Wt = []; T = []; nv = 0
                    for a, q in bl:
                        g = s.block(a, q, soft); n = g['n']
                        if not n: continue
                        if soft:
                            for l in g['inf']:
                                p = np.zeros(3); m = np.zeros(3); j = [0] * 8; w = [0.] * 8
                                for k, (slot, pw, nn) in enumerate(l):
                                    bn = nd['palette'][slot] if slot < len(nd['palette']) else 255; X = W[bn] if bn < len(W) else I4
                                    p += X[:3, :3] @ pw[:3] + X[:3, 3] * pw[3]; m += X[:3, :3] @ nn; j[k] = bn if bn < len(W) else 0; w[k] = float(pw[3])
                                P.append(p); N.append(m); J.append(j); Wt.append(w)
                        else:
                            P += list(g['pos'] @ M[:3, :3].T + M[:3, 3]); N += list(g['nrm'] @ M[:3, :3].T); J += [[max(rb, 0)] + [0] * 7] * n; Wt += [[1.] + [0.] * 7] * n
                        UV += list(g['uv']); C += list(g['color'])
                        i = np.arange(2, n)[~g['skip'][2:]]; t = np.stack([i - 2, i - 1, i], 1); odd = i & 1 == 1; t[odd] = t[odd][:, [1, 0, 2]]; T.append(t + nv); nv += n
                    if not nv: continue
                    P = np.array(P); N = np.array(N); T = np.concatenate(T); ln = np.linalg.norm(N, axis=1); N = N / np.where(ln > 0, ln, 1)[:, None]
                    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); ar = np.linalg.norm(fn, axis=1); T = T[ar > 1e-12]; fn = fn[ar > 1e-12]
                    d = (fn * N[T].sum(1)).sum(1); s.agree[0] += int((d >= 0).sum()); s.agree[1] += int((d < 0).sum()); T[d < 0] = T[d < 0][:, [0, 2, 1]]
                    yield dict(state=s.bone_state.get(rb, 0), node=ni, shape=so, passes=nd['passes'], soft=soft, shader=shader, tex=tex, mate=mate, bone=rb, pos=P, nrm=N, uv=np.array(UV), color=np.array(C), joints=np.array(J), weights=np.array(Wt), tri=T, strips=len(bl))
    # ---- textures (vgsdecode.py)
    def textures(s):
        """{material pointer: RGBA image}"""
        from . import vgsdecode as vgs
        v = s.vgs = vgs.Vgs(s.b, s.o_tex); off = {}
        for m in v.materials: off.setdefault((m['set'], m['mat']), m['off'] + s.o_tex)
        out = {}
        for t in vgs.textures(v):
            for m in t['mats']:
                if t.get('img') is not None: out[off[0, m]] = t['img']
        return out
    def blends(s):
        """{material pointer: GS ALPHA value}; call after textures()."""
        from . import vgsdecode as vgs
        return {m['off'] + s.o_tex: next((x & 255 for r, x in m['regs'] if r in (0x42, 0x43)), None) for m in s.vgs.materials if 'regs' in m}
