"""urbanreign_vmd - Blender addon: import Urban Reign (PS2) VMD character models.

File > Import > Urban Reign VMD (.vmd). Works with Blender 3.6 and newer.
Builds an armature (named bones, bind pose) and a skinned mesh (vertex groups
from the game's skin palette, UVs, vertex colors, VGS textures). The same
importer handles weapons, rats and stages, not just fighters.
"""
bl_info = {
    "name": "Urban Reign VMD",
    "author": "URDecomp",
    "version": (1, 11, 0),
    "blender": (3, 6, 0),
    "location": "File > Import > Urban Reign VMD / Urban Reign Motion GYU",
    "description": ("Imports Urban Reign (PS2) assets."),
    "category": "Import-Export",
}
import os, inspect
import bpy
from .importer import import_vmd
from .clipimport import import_clip


class IMPORT_SCENE_OT_ur_vmd(bpy.types.Operator):
    bl_idname = "import_scene.ur_vmd"
    bl_label = "Import Urban Reign VMD"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(name="File", subtype='FILE_PATH')
    directory: bpy.props.StringProperty(subtype='DIR_PATH')
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)
    auto_shading: bpy.props.BoolProperty(name="Auto-Shading", default=False,
                                         description="Weld duplicate vertices by distance, then shade smooth")

    def execute(self, context):
        from .importer import import_vmd
        paths = []
        if os.path.isdir(self.filepath):
            paths = [os.path.join(self.filepath, f.name) for f in self.files if f.name.lower().endswith('.vmd')]
        elif self.filepath:
            paths = [self.filepath]
        if not paths:
            self.report({'ERROR'}, 'no .vmd files selected')
            return {'CANCELLED'}
        done = []
        for p in paths:
            name = os.path.splitext(os.path.basename(p))[0]
            try:
                with open(p, 'rb') as f:
                    data = f.read()
                kw = dict(auto_shading=self.auto_shading) if 'auto_shading' in inspect.signature(import_vmd).parameters else {}
                arm, obj = import_vmd(data, name=name, collection=context.collection, **kw)
                done.append(name)
            except Exception as e:
                self.report({'ERROR'}, '%s: %s' % (name, e))
        if done:
            self.report({'INFO'}, 'imported %d model(s): %s' % (len(done), ', '.join(done[:8])))
            return {'FINISHED'}
        return {'CANCELLED'}

    @classmethod
    def poll(cls, context):
        return context is not None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


class IMPORT_SCENE_OT_ur_gyu(bpy.types.Operator):
    bl_idname = "import_scene.ur_gyu"
    bl_label = "Import Urban Reign Motion (.gyu)"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(name="File", subtype='FILE_PATH')
    directory: bpy.props.StringProperty(subtype='DIR_PATH')
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)

    def execute(self, context):
        from .clipimport import import_clip
        paths = []
        if os.path.isdir(self.filepath):
            paths = [os.path.join(self.filepath, f.name) for f in self.files if f.name.lower().endswith('.gyu')]
        elif self.filepath:
            paths = [self.filepath]
        arm = context.view_layer.objects.active
        if arm is None or arm.type != 'ARMATURE':
            self.report({'ERROR'}, 'select the imported armature (object mode) first')
            return {'CANCELLED'}
        done = []
        for p in paths:
            name = os.path.splitext(os.path.basename(p))[0]
            try:
                import_clip(p, arm, name=name)
                done.append(name)
            except Exception as e:
                self.report({'ERROR'}, '%s: %s' % (name, e))
        if done:
            self.report({'INFO'}, 'imported %d action(s): %s' % (len(done), ', '.join(done[:8])))
            return {'FINISHED'}
        return {'CANCELLED'}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


def menu_func(self, context):
    self.layout.operator(IMPORT_SCENE_OT_ur_vmd.bl_idname, text="Urban Reign VMD (.vmd)")
    self.layout.operator(IMPORT_SCENE_OT_ur_gyu.bl_idname, text="Urban Reign Motion (.gyu)")


def register():
    bpy.utils.register_class(IMPORT_SCENE_OT_ur_vmd)
    bpy.utils.register_class(IMPORT_SCENE_OT_ur_gyu)
    bpy.types.TOPBAR_MT_file_import.append(menu_func)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func)
    bpy.utils.unregister_class(IMPORT_SCENE_OT_ur_vmd)
    bpy.utils.unregister_class(IMPORT_SCENE_OT_ur_gyu)


if __name__ == "__main__":
    register()
