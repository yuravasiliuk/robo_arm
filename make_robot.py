"""Build v1_robot/robotic_arm_v1_sim.urdf from the CAD export, adding:
  - a text decal on both side faces of the L2 link (Upper_arm tube),
  - a massless `tcp` link between the fingertips (for IK / rewards).
The CAD export is left untouched; rerun after re-exporting or to change the text:
  python make_robot.py ["Some Text"]
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_DIR = os.path.join(HERE, 'v1_robot')
SRC = os.path.join(ROBOT_DIR, 'robotic_arm_v1.urdf')
DST = os.path.join(ROBOT_DIR, 'robotic_arm_v1_sim.urdf')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

# Decal plate in Upper_arm *mesh* (CAD) coords: the flat part of the 20x40 mm tube
# between the shoulder and elbow brackets. Faces at y=0.075 (outer) / 0.055 (inner), +0.5 mm.
X0, X1, Z0, Z1 = 0.095, 0.305, 0.163, 0.197
Y_OUT, Y_IN = 0.0755, 0.0545
UPPER_ARM_VISUAL = '<origin xyz="-0.18 0 -0.029500000000000002" rpy="-1.5707963267948966 0 -1.5707963267948966"/>'
LINK_RGB = (232, 228, 218)  # Upper_arm_color of the CAD export: plate blends into the tube, only the text shows
TCP_OFFSET = 0.081  # fingertip centre along the Gripper z (roll) axis, measured from the meshes


def make_texture(text, path, h=332):
    # Width a multiple of 4: OpenGL reads RGB rows 4-byte aligned, other widths shear the text like italics.
    w = round(h * (X1 - X0) / (Z1 - Z0) / 4) * 4
    img = Image.new('RGB', (w, h), LINK_RGB)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT, int(h * 0.62))
    except OSError:  # ponytail: no DejaVu -> Pillow's bundled font
        font = ImageFont.load_default(size=int(h * 0.62))
    while draw.textlength(text, font=font) > w * 0.92:  # shrink long text to fit
        font = font.font_variant(size=int(font.size * 0.95))
    draw.text((w / 2, h / 2), text, fill=(0, 0, 0), font=font, anchor='mm')
    img.save(path)


def make_obj(path):
    # Two quads, each upright and left-to-right readable from its own side at the zero pose.
    v = [(X1, Y_OUT, Z0), (X0, Y_OUT, Z0), (X0, Y_OUT, Z1), (X1, Y_OUT, Z1),  # outer, normal +y
         (X0, Y_IN, Z0), (X1, Y_IN, Z0), (X1, Y_IN, Z1), (X0, Y_IN, Z1)]      # inner, normal -y
    lines = ['mtllib label.mtl', 'usemtl label']
    lines += [f'v {x} {y} {z}' for x, y, z in v]
    lines += ['vt 0 0', 'vt 1 0', 'vt 1 1', 'vt 0 1', 'vn 0 1 0', 'vn 0 -1 0']
    lines += ['f 1/1/1 2/2/1 3/3/1 4/4/1', 'f 5/1/2 6/2/2 7/3/2 8/4/2']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def build(text='Hitachi Digital'):
    label_dir = os.path.join(ROBOT_DIR, 'label')
    os.makedirs(label_dir, exist_ok=True)
    make_texture(text, os.path.join(label_dir, 'label.png'))
    make_obj(os.path.join(label_dir, 'label.obj'))
    with open(os.path.join(label_dir, 'label.mtl'), 'w') as f:
        f.write('newmtl label\nKa 1 1 1\nKd 1 1 1\nmap_Kd label.png\n')

    urdf = open(SRC).read()
    # Visuals the CAD export left without a material get pybullet's rainbow palette in the GUI.
    parts = urdf.split('</visual>')
    for i in range(len(parts) - 1):
        if '<material' not in parts[i].rsplit('<visual>', 1)[-1]:
            parts[i] += '  <material name="dark_grey"><color rgba="0.3 0.3 0.32 1"/></material>\n    '
    urdf = '</visual>'.join(parts)
    decal = f'''
    <visual>
      {UPPER_ARM_VISUAL}
      <geometry><mesh filename="label/label.obj"/></geometry>
      <material name="label"><color rgba="1 1 1 1"/><texture filename="label/label.png"/></material>
    </visual>'''
    tcp = f'''
  <link name="tcp">
    <inertial><mass value="0.0001"/><inertia ixx="1e-9" ixy="0" ixz="0" iyy="1e-9" iyz="0" izz="1e-9"/></inertial>
  </link>
  <joint name="tcp_fixed" type="fixed">
    <parent link="Gripper"/>
    <child link="tcp"/>
    <origin xyz="0 0 {TCP_OFFSET}" rpy="0 0 0"/>
  </joint>
</robot>'''
    # Insert the decal right after Upper_arm's mesh visual.
    anchor = '<geometry><mesh filename="robotic_arm_v1-Upper_arm.stl"/></geometry>'
    i = urdf.index('</visual>', urdf.index(anchor)) + len('</visual>')
    urdf = urdf[:i] + decal + urdf[i:]
    urdf = urdf.replace('<link name="base_link">\n  </link>',  # silence pybullet's "mass=1" warning
                        '<link name="base_link"><inertial><mass value="0"/>'
                        '<inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial></link>')
    urdf = urdf[:urdf.rindex('</robot>')] + tcp.lstrip('\n') + '\n'
    with open(DST, 'w') as f:
        f.write(urdf)
    return DST


if __name__ == '__main__':
    print('wrote', build(*sys.argv[1:2]))
