"""Blender entry point:
    blender -b -P scripts/render_scene.py -- --scene scene.json --out frames/ --quality draft
"""
import os
import sys

try:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:  # some Blender builds do not define __file__
    ROOT = os.getcwd()
sys.path.insert(0, ROOT)

from chemistry_studio.rendering.blender_renderer import main  # noqa: E402

main()
