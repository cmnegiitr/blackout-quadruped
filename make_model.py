"""Build blackout.xml: the Unitree Go1 from MuJoCo Menagerie (BSD-3), set up for 50 Hz learned control.
Visual meshes are left out here; the web page draws them itself."""
import re, sys
src = open("men/unitree_go1/go1.xml").read()
src = re.sub(r'<option[^>]*/>', '<option timestep="0.004" iterations="4" ls_iterations="8" cone="pyramidal"><flag eulerdamp="enable"/></option>', src)
src = re.sub(r'<asset>.*?</asset>', '', src, flags=re.S)
src = re.sub(r'\s*<geom class="visual"[^>]*/>', '', src)
src = re.sub(r'<default class="visual">.*?</default>', '', src, flags=re.S)
src = re.sub(r'<keyframe>.*?</keyframe>', '', src, flags=re.S)
src = src.replace('<position kp="100" forcerange="-23.7 23.7"/>', '<position kp="45" forcerange="-23.7 23.7"/>')
src = src.replace('damping="2" armature="0.01"', 'damping="1" armature="0.01"')
# parts touch the floor, not each other
src = src.replace('<geom friction="0.6" margin="0.001" condim="1"/>', '<geom friction="0.6" condim="3" contype="0" conaffinity="1"/>')
src = src.replace('priority="1" solimp="0.015 1 0.023" condim="6"\n            friction="0.8 0.02 0.01"', 'priority="1" condim="3" friction="0.8 0.02 0.01"')
src = src.replace('<worldbody>', '<worldbody>\n    <geom name="floor" type="plane" size="0 0 1" contype="1" conaffinity="0"/>', 1)
sens = "".join(f'<framepos name="p_{f}" objtype="site" objname="{f}"/><framelinvel name="v_{f}" objtype="site" objname="{f}"/>' for f in ("FR", "FL", "RR", "RL"))
src = re.sub(r'<sensor>.*?</sensor>', '', src, flags=re.S).replace('</mujoco>', f'  <sensor>{sens}</sensor>\n</mujoco>')
open("blackout.xml", "w").write(src)
import mujoco
m = mujoco.MjModel.from_xml_path("blackout.xml")
print(m.nq, m.nv, m.nu, m.ngeom, m.nsensordata, [m.actuator(i).name for i in range(m.nu)], m.body_mass.sum())
