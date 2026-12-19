# Installs the MPFB (MakeHuman for Blender) extension into a pip "bpy" or a Blender install.
# usage: git clone --depth 1 https://github.com/makehumancommunity/mpfb2 && (cd mpfb2/src && zip -qr /tmp/mpfb.zip mpfb)
#        python install_mpfb.py   (with the bpy module), or blender -b --python install_mpfb.py
import bpy
bpy.ops.extensions.package_install_files(filepath="/tmp/mpfb.zip", repo="user_default", enable_on_install=True)
bpy.ops.wm.save_userpref()
