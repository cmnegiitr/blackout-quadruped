"""Pack the robot and the trained brains for the web page: docs/robot.json and docs/brains.json."""
import base64, json, re, sys
import fast_simplification, mujoco, numpy as np, torch, trimesh

b64 = lambda a, t: base64.b64encode(np.ascontiguousarray(a, dtype=t).tobytes()).decode()


def robot(faces=5000):
    m = mujoco.MjModel.from_xml_path("blackout.xml")
    menagerie = mujoco.MjModel.from_xml_path("men/unitree_go1/go1.xml")
    meshes = {}
    for i in range(menagerie.nmesh):
        name = menagerie.mesh(i).name
        t = trimesh.load(f"men/unitree_go1/assets/{name}.stl"); t.merge_vertices()
        keep = faces * (2 if name == "trunk" else 1)
        v, f = fast_simplification.simplify(t.vertices.astype(np.float32), t.faces, target_count=min(keep, len(t.faces)))
        meshes[name] = dict(v=b64(np.round(v * 2e4), np.int16), f=b64(f, np.uint16)); print(name, len(t.faces), "->", len(f))
    # raw STL coordinates, so take each visual geom's placement from the XML and not the compiled model
    src, parts = open("men/unitree_go1/go1.xml").read(), []
    body = None
    for tag in re.findall(r"<body [^>]*>|<geom class=\"visual\"[^>]*/>", src):
        if tag.startswith("<body"): body = re.search(r'name="(\w+)"', tag)[1]
        else:
            q = re.search(r'quat="([^"]+)"', tag)
            parts.append(dict(body=m.body(body).id, mesh=re.search(r'mesh="(\w+)"', tag)[1], quat=[float(x) for x in q[1].split()] if q else [1, 0, 0, 0]))
    json.dump(dict(xml=open("blackout.xml").read(), meshes=meshes, parts=parts, feet=[m.geom(f).id for f in ("FR", "FL", "RR", "RL")]), open("docs/robot.json", "w"))
    print(len(parts), "visual parts")


def brains(seed=0):
    out = {}
    for kind in ("reflex", "memory"):
        try: sd = torch.load(f"runs/{kind}_{seed}/actor.pt")
        except FileNotFoundError: print("not trained yet:", kind); continue
        out[kind] = {k: dict(shape=list(v.shape), data=b64(v.numpy(), np.float32)) for k, v in sd.items() if k != "logstd"}
    json.dump(out, open("docs/brains.json", "w"))


if __name__ == "__main__":
    if "brains" not in sys.argv: robot()
    brains(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 0)
