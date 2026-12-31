"""clipimport.py - turn one .gyu clip file into a Blender action on an armature.

Every joint bone is driven from the game's own forward kinematics (the axis-
aligned joint chain of pose(): R[j] = R[par] @ L[j], P[j] = P[par] + R[par] @
T[j], par = base joint for VMD parent 255). The bone-local delta is then
rest_j^-1 @ rest_par @ world(parent)^-1 @ world(j), with worlds conjugated by
the model-import rotation, so each bone's world matrix equals the game's by
construction. Rotation tracks become euler keys, position tracks feed the
chain, the root track scales by the body scale (0x22C778) and the toes are
fixed at Rz(-0.25) turns like pose().
"""
import os, json, math
import bpy
import numpy as np
from .gyudecode import Bank, JOINT, euler as geuler

# clip data lives in the game's motion space (Y up, +Z forward); the armature's
# rest frames are in the VMD-rotated Blender space (Z up, -Y forward)
M3 = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def euler_xyz(R):
    """XYZ euler (radians) of the game's Rz*Ry*Rx matrix"""
    sy = max(-1.0, min(1.0, -float(R[2, 0])))
    return math.atan2(float(R[2, 1]), float(R[2, 2])), math.asin(sy), math.atan2(float(R[1, 0]), float(R[0, 0]))


def keys(action, path, group, vals):
    n = len(vals[0])
    for k in range(3):
        fc = action.fcurves.new(path, index=k, action_group=group)
        fc.keyframe_points.add(n)
        for i, v in enumerate(vals[k]): fc.keyframe_points[i].co = (i, v)
        fc.update()


def import_clip(path, arm, name=None):
    """Build one action from one clip file and attach it to the armature."""
    bank = Bank(open(path, 'rb').read())
    clip = bank.clip(0)
    jmap = json.loads(arm.get('ur_joints', '{}'))
    offmap = json.loads(arm.get('ur_off', '{}'))
    parmap = json.loads(arm.get('ur_par', '{}'))
    joints = sorted(int(j) for j in jmap)
    scale = float(arm.get('ur_scale', 1.0))
    frames = clip.frames
    bn = {j: jmap[str(j)] for j in joints}
    bone = {j: arm.data.bones[bn[j]] for j in joints}
    joint_of = {v.name: k for k, v in bone.items()}

    trk = {}
    for c in range(len(clip.flags)):
        j = JOINT[c] if c < len(JOINT) else -1
        if j >= 0: trk.setdefault(j, [None, None])[0 if clip.flags[c] else 1] = c
    off = {j: np.array(offmap.get(str(j), [0., 0., 0.])) for j in joints}
    par_j = {j: (1 if parmap.get(str(j)) == 255 else int(parmap.get(str(j), 255)) + 2) for j in joints}
    TOES = (18, 22)

    name = name or os.path.splitext(os.path.basename(path))[0]
    action = bpy.data.actions.get(name)
    if action is not None:                      # re-importing the same clip: rebuild in place
        for fc in list(action.fcurves): action.fcurves.remove(fc)
    else:
        action = bpy.data.actions.new(name)
    xs = {j: [] for j in joints}; ys = {j: [] for j in joints}; zs = {j: [] for j in joints}
    lx = {j: [] for j in joints}; ly = {j: [] for j in joints}; lz = {j: [] for j in joints}
    for f in range(frames):
        # game FK in motion space; base joints 0/1 carry the root track
        Wr = {0: np.eye(3), 1: np.eye(3)}
        Wp = {0: np.array(clip.sample(trk[0][1], f)) * scale if trk.get(0, [None, None])[1] is not None else np.zeros(3),
              1: np.zeros(3)}
        if trk.get(0, [None, None])[1] is not None: Wp[1] = Wp[0]
        for j in joints:
            p = par_j[j]
            rc, pc = trk.get(j, (None, None))
            Lj = clip.sample(rc, f) if rc is not None else np.eye(3)
            if j in TOES: Lj = geuler((0, 0, -0.25))
            Tj = (clip.sample(pc, f) * scale) if (pc is not None and j == 0) else (clip.sample(pc, f) if pc is not None else off[j])
            Wr[j] = Wr[p] @ Lj
            Wp[j] = Wp[p] + Wr[p] @ Tj
        for j in joints:
            p = par_j[j]
            # rest frames are A4 @ W_bind (a product, not a conjugation), so the
            # target world is A4 @ G_world as-is
            Bl = np.eye(4); Bl[:3, :3] = M3 @ Wr[j]; Bl[:3, 3] = M3 @ Wp[j]
            b = bone[j]
            rest_j = np.array(b.matrix_local)
            pb = b.parent
            if pb is None:
                D = np.linalg.inv(rest_j) @ Bl
            else:
                pj = joint_of.get(pb.name)
                if pj is None:                      # parent is a non-joint bone: at its rest world
                    D = np.linalg.inv(rest_j) @ Bl
                else:
                    Wp_b = np.eye(4); Wp_b[:3, :3] = M3 @ Wr[pj]; Wp_b[:3, 3] = M3 @ Wp[pj]
                    D = np.linalg.inv(rest_j) @ np.array(pb.matrix_local) @ np.linalg.inv(Wp_b) @ Bl
            x, y, z = euler_xyz(D[:3, :3])
            xs[j].append(x); ys[j].append(y); zs[j].append(z)
            lx[j].append(D[0, 3]); ly[j].append(D[1, 3]); lz[j].append(D[2, 3])
            arm.pose.bones[bn[j]].rotation_mode = 'XYZ'
    for j in joints:
        keys(action, 'pose.bones["%s"].rotation_euler' % bn[j], bn[j], (xs[j], ys[j], zs[j]))
        keys(action, 'pose.bones["%s"].location' % bn[j], bn[j], (lx[j], ly[j], lz[j]))
    action.frame_start = 0
    action.frame_end = max(frames - 1, 0)
    sc = bpy.context.scene
    sc.frame_start = 0
    sc.frame_end = int(action.frame_end)
    if arm.animation_data is None: arm.animation_data_create()
    arm.animation_data.action = action          # repeated imports replace the active action
    return action
