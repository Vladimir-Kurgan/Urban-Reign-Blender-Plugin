"""importer.py - build a Blender armature + skinned mesh from one Urban Reign VMD.

VMD space: metres, Y up, fighters face -X.  Blender: Z up, face -Y.
The map is the cyclic rotation (x,y,z) -> (y,z,x), applied to mesh data and to
every bone bind matrix, so bone rest matrices equal the rotated bind matrices.
Bone roll is set in a second pass: commit with roll 0, read back Blender's
actual roll-0 X axis per bone, then turn it onto the bind X — exact for any
direction convention Blender uses internally.
"""
import struct, math, json
import bpy
import numpy as np
from .vmdparse import Vmd

M3 = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])      # rows of the VMD->Blender rotation
A4 = np.eye(4); A4[:3, :3] = M3


def rot_pts(p):
    return p @ M3.T


def bone_frames(Wp):
    """(head, y axis, x axis) per bone from rotated bind matrices."""
    out = []
    for w in Wp:
        h = w[:3, 3].copy()
        y = w[:3, 1].copy(); ny = np.linalg.norm(y)
        y = y / ny if ny > 1e-9 else np.array([0., 0., 1.])
        x = w[:3, 0].copy(); x -= y * float(x @ y); nx = np.linalg.norm(x)
        x = x / nx if nx > 1e-9 else np.array([1., 0., 0.])
        out.append((h, y, x))
    return out


def image_for(arr, blend, name):
    """VGS RGBA (h,w,4 uint8, PS2 alpha 0/0x80) -> Blender image, adjusted for blend."""
    t = arr.astype(np.float32)
    if blend in (0x0A, None):
        t[..., 3] = 255.
    elif blend == 0x48:                                     # additive: brightness moved into alpha
        l = t[..., :3].max(-1)
        t = np.dstack([t[..., :3] * (255. / np.maximum(l, 1.))[..., None], l * t[..., 3] / 255.])
    h, w, _ = t.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    img.pixels.foreach_set(np.flipud(t).astype(np.float32).ravel() / 255.)
    return img


def import_vmd(data, name=None, collection=None, auto_shading=False):
    """Build armature + mesh for one VMD's bytes. Returns (arm_obj, mesh_obj).
    auto_shading welds duplicate vertices by distance (0.1 mm) at the end of the
    import and shades smooth without crease splits. The model is grounded by
    default and both objects sit at the world origin: the lift that puts the
    lowest mesh vertex on Z = 0 is baked into the vertices and bind matrices."""
    v = Vmd(data)
    if name is None: name = 'vmd'
    W = v.bind()
    Wp = [A4 @ w for w in W]
    coll = collection or bpy.context.collection

    # ---- mesh: merge every node/shape/draw-state group
    ims = v.textures(); BL = v.blends()
    P = []; N = []; UV = []; C = []; J = []; Wt = []; T = []; MI = []
    mats = {}; mat_list = []; nv = 0
    groups = list(v.meshes())
    # PS2 packs each material's UVs into its own region, often mirrored (u in [-1,0])
    # or wrapped (v in [1,2]); sampling is mod-wrap, so shifting each material's
    # island into 0..1 is identical on the model and clean in the UV editor
    bbox = {}
    for m in groups:
        t = m['tex'] if m['tex'] in ims else None
        b = bbox.setdefault(t, [1e9, 1e9, -1e9, -1e9])
        u = m['uv']
        b[0] = min(b[0], float(u[:, 0].min())); b[1] = min(b[1], float(u[:, 1].min()))
        b[2] = max(b[2], float(u[:, 0].max())); b[3] = max(b[3], float(u[:, 1].max()))
    # wrap by integer floors (the mod-1 equivalent of the PS2 wrap); a fractional
    # shift would move the island onto a different part of the texture sheet
    norm = {t: ((1.0 / (b[2] - b[0]) if b[2] - b[0] > 1 else 1.0),
                (1.0 / (b[3] - b[1]) if b[3] - b[1] > 1 else 1.0),
                math.floor(b[0]), math.floor(b[1])) for t, b in bbox.items()}
    for m in groups:
        t = m['tex'] if m['tex'] in ims else None
        bl = BL.get(t)
        if t not in mats:
            mn = '%s_%x%s' % (name, t or 0, {0x48: '_add', 0x42: '_sub'}.get(bl, ''))
            mat = bpy.data.materials.new(mn); mat.use_nodes = True
            nt = mat.node_tree; bsdf = nt.nodes.get('Principled BSDF')
            # flat matte: the PS2 look is unlit diffuse, no specular sheen
            if bsdf is not None:
                bsdf.inputs['Roughness'].default_value = 1.0
                bsdf.inputs['Metallic'].default_value = 0.0
                for nm in ('Specular', 'Specular IOR Level'):      # 3.6 / 4.x
                    if nm in bsdf.inputs: bsdf.inputs[nm].default_value = 0.0
            if t is not None:
                img = image_for(ims[t], bl, mn + '_tex')
                tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; tn.location = (-600, 300)
                nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
                if bl not in (0x0A, None): nt.links.new(tn.outputs['Alpha'], bsdf.inputs['Alpha'])
            if hasattr(mat, 'surface_render_method'):               # Blender 4.2+
                mat.surface_render_method = 'BLENDED' if bl not in (0x0A, None) else 'DITHERED'
            else:                                                    # Blender 3.6-4.1
                mat.blend_method = 'BLEND' if bl not in (0x0A, None) else 'OPAQUE'
            mats[t] = len(mat_list); mat_list.append(mat)
        n = len(m['pos'])
        P.append(rot_pts(m['pos'])); N.append(rot_pts(m['nrm']))
        # raw UVs shifted per material into 0..1 (identical sampling), V flipped for Blender
        su, sv, u0, v0 = norm[t]
        uv = m['uv'].copy()
        uv[:, 0] = (uv[:, 0] - u0) * su
        uv[:, 1] = (uv[:, 1] - v0) * sv
        uv[:, 1] = 1. - uv[:, 1]
        UV.append(uv); C.append(m['color'].astype(np.float32) / 128.)
        J.append(m['joints']); Wt.append(m['weights']); T.append(m['tri'] + nv)
        MI += [mats[t]] * len(m['tri']); nv += n
    if not nv:
        raise ValueError('%s: no geometry' % name)
    P = np.concatenate(P); N = np.concatenate(N); UV = np.concatenate(UV)
    C = np.concatenate(C).reshape(-1, 4); J = np.concatenate(J); Wt = np.concatenate(Wt); T = np.concatenate(T)
    # per-loop UV and colour, taken before any welding: a welded vertex keeps one
    # loop's data per loop, not the first copy's
    loop_vert0 = np.asarray(T).reshape(-1)
    loop_uv = UV[loop_vert0]; loop_col = C[loop_vert0]
    if auto_shading:
        key = np.round(P / 1e-4).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        P = P[first]; N = N[first]; T = inv[T]
        loop_vert = inv[loop_vert0]
        vmap = inv
    else:
        loop_vert = loop_vert0
        vmap = np.arange(len(P))
    # ground the model and put the objects at the world origin: bake the lift
    dz = -float(P[:, 2].min())
    P[:, 2] += dz
    for w in Wp: w[2, 3] += dz
    frames = bone_frames(Wp)

    # ---- armature
    ad = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, ad)
    coll.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    kids = {}
    for i, x in enumerate(v.bones):
        if x['parent'] < i: kids.setdefault(x['parent'], []).append(i)
    ebs = []
    bnames = []
    used = {}
    for i, x in enumerate(v.bones):
        bn = x['name'].strip() or 'bone_%02d' % i
        if bn in used: used[bn] += 1; bn = '%s_%d' % (bn, used[bn])
        else: used[bn] = 0
        eb = ad.edit_bones.new(bn); ebs.append(eb)
        bnames.append(bn)
        h, y, xd = frames[i]
        eb.head = tuple(h)
        if kids.get(i):
            L = min(float(np.linalg.norm(frames[k][0] - h)) for k in kids[i])
            L = max(0.02, min(L, 5.0))
        else:
            L = 0.15
        eb.tail = tuple(h + y * L)
        if x['parent'] < i: eb.parent = ebs[x['parent']]
    bpy.ops.object.mode_set(mode='OBJECT')

    # Second pass: Blender's roll-0 reference frame is not a simple function of the
    # bone direction, so commit with roll 0, read back each bone's actual X axis and
    # set the roll that turns it onto the bind X. Exact by construction.
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(len(v.bones)):
        eb = ad.edit_bones[bnames[i]]
        x0 = np.array(arm.data.bones[bnames[i]].matrix_local)[:3, 0]
        h, y, xd = frames[i]
        eb.roll = math.atan2(float(np.dot(np.cross(x0, xd), y)), float(np.dot(x0, xd)))
    bpy.ops.object.mode_set(mode='OBJECT')
    # joint map for the motion importer: motion track joint = model bone id + 2
    jmap = {}
    joff = {}
    jpar = {}
    for i, x in enumerate(v.bones):
        if x['type'] not in (0, 2): continue        # the motion skeleton counts joint/object bones only
        j = x['id'] + 2
        if 2 <= j < 24: jmap[str(j)] = bnames[i]
        if 2 <= j < 24: joff[str(j)] = [float(z) for z in x['pos']]
        if 2 <= j < 24: jpar[str(j)] = int(x['parent'])
        if j == 15: arm['ur_scale'] = float(x['pos'][0]) / 0.16   # body scale for root motion, 0x22C778
    arm['ur_off'] = json.dumps(joff)
    arm['ur_par'] = json.dumps(jpar)
    arm['ur_joints'] = json.dumps(jmap)

    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P)); me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    me.loops.add(len(loop_vert)); me.loops.foreach_set('vertex_index', loop_vert.astype(np.int32))
    me.polygons.add(len(T)); me.polygons.foreach_set('loop_start', (np.arange(len(T)) * 3).astype(np.int32))
    me.polygons.foreach_set('material_index', np.array(MI, np.int32))
    uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', loop_uv.astype(np.float32).ravel())
    ca = me.color_attributes.new(name='Col', type='BYTE_COLOR', domain='CORNER')
    ca.data.foreach_set('color', loop_col.astype(np.float32).ravel())
    # the foreach_set writes above leave the mesh unflagged; edit mode reads the raw
    # buffer and crashes without this
    me.update()
    for p in me.polygons: p.use_smooth = True
    if not auto_shading:
        # smooth along the strips, hard at creases wider than 45 degrees, like the
        # game's normal seams; duplicated strip vertices keep the seams hard for free
        ef = {}
        for pi, p in enumerate(me.polygons):
            for li in p.loop_indices: ef.setdefault(me.loops[li].edge_index, []).append(pi)
        nrm = [np.array(p.normal) for p in me.polygons]
        lim = math.cos(math.radians(45.0))
        for e, fs in ef.items():
            if len(fs) == 2 and float(np.dot(nrm[fs[0]], nrm[fs[1]])) < lim:
                me.edges[e].use_edge_sharp = True
        if hasattr(me, 'use_auto_smooth'):                 # Blender 3.6-4.0
            me.use_auto_smooth = True
            me.auto_smooth_angle = math.radians(45.0)
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    for mat in mat_list: obj.data.materials.append(mat)

    # ---- vertex groups from the skin palette + weights
    # weights of welded copies are accumulated onto the merged vertex
    acc = {}
    for vi in range(J.shape[0]):
        for k in range(J.shape[1]):
            w = Wt[vi, k]
            if w <= 0: continue
            bi = int(J[vi, k])
            if bi >= len(bnames): continue
            d = acc.setdefault(bi, {})
            d[int(vmap[vi])] = d.get(int(vmap[vi]), 0.) + float(w)
    for bi, d in acc.items():
        g = obj.vertex_groups.new(name=bnames[bi])
        for vi, w in d.items(): g.add([vi], w, 'REPLACE')
    mod = obj.modifiers.new('Armature', 'ARMATURE'); mod.object = arm
    obj.parent = arm
    return arm, obj
