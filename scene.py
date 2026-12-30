import bpy, bmesh, numpy as np
from math import sin, cos, pi, radians, sqrt, hypot
from mathutils import Vector, Matrix
W, H, FPS, N = 1280, 720, 24, 240
SPEED, X0, R = 5, -25, .21
rng = np.random.default_rng(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
link = sc.collection.objects.link

def mat(name, col=(.5, .5, .5), rough=.5, metal=0, emit=0, coat=0, vary=0, scale=4, bump=0, sample=True, ecol=None):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); I = b.inputs
    c = (*col, 1)
    I['Base Color'].default_value = c; I['Roughness'].default_value = rough; I['Metallic'].default_value = metal
    I['Coat Weight'].default_value = coat; I['Coat Roughness'].default_value = .06
    if emit: I['Emission Color'].default_value = (*(ecol or col), 1); I['Emission Strength'].default_value = emit
    if vary or bump:
        tc = nt.nodes.new('ShaderNodeTexCoord'); no = nt.nodes.new('ShaderNodeTexNoise')
        no.inputs['Scale'].default_value = scale; no.inputs['Detail'].default_value = 5
        nt.links.new(tc.outputs['Object'], no.inputs['Vector'])
    if vary:
        r = nt.nodes.new('ShaderNodeValToRGB'); e = r.color_ramp.elements
        e[0].position, e[1].position = .32, .68
        e[0].color = (*[x*(1-vary) for x in col], 1); e[1].color = (*[min(1, x*(1+vary*.4)) for x in col], 1)
        nt.links.new(no.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], I['Base Color'])
    if bump:
        bu = nt.nodes.new('ShaderNodeBump'); bu.inputs['Strength'].default_value = bump; bu.inputs['Distance'].default_value = .02
        nt.links.new(no.outputs[0], bu.inputs['Height']); nt.links.new(bu.outputs[0], I['Normal'])
    if not sample: m.cycles.emission_sampling = 'NONE'
    return m

# ---- mesh primitives: each returns (verts, faces)
def bm_out(bm):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.verts.index_update()
    r = [tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces]; bm.free(); return r
def bevel(bm, b, seg=3):
    if b: bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, segments=seg, profile=.5, affect='EDGES', clamp_overlap=True)
def box(x, y, z, sx, sy, sz, b=0, rot=None):
    if b:
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts); bevel(bm, b); V, F = bm_out(bm)
    else:
        V = [(i*sx/2, j*sy/2, k*sz/2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    M = Matrix.Translation((x, y, z)) @ (rot or Matrix())
    return [tuple(M @ Vector(v)) for v in V], F
RY = lambda a: Matrix.Rotation(radians(a), 4, 'Y'); RZ = lambda a: Matrix.Rotation(radians(a), 4, 'Z'); RX = lambda a: Matrix.Rotation(radians(a), 4, 'X')
def prism(poly, y0, y1, b=0):
    bm = bmesh.new(); f = bm.faces.new([bm.verts.new((p[0], y0, p[1])) for p in poly])
    g = bmesh.ops.extrude_face_region(bm, geom=[f]); bmesh.ops.translate(bm, vec=(0, y1-y0, 0), verts=[v for v in g['geom'] if isinstance(v, bmesh.types.BMVert)])
    bevel(bm, b); return bm_out(bm)
def loft(rings, closed=True, cap0=True, cap1=True):
    n = len(rings[0]); V = [tuple(p) for r in rings for p in r]; F = []
    for i in range(len(rings)-1):
        for j in range(n if closed else n-1):
            k = (j+1) % n; F.append((i*n+j, i*n+k, i*n+n+k, i*n+n+j))
    if cap0: F.append(tuple(range(n))[::-1])
    if cap1: F.append(tuple(range(len(V)-n, len(V))))
    return V, F
def spline(P, k=6):
    P = [np.array(p, float) for p in P]
    if len(P) < 3: return P
    Q = [2*P[0]-P[1]]+P+[2*P[-1]-P[-2]]; out = []
    for i in range(1, len(Q)-2):
        a, b, c, d = Q[i-1:i+3]
        for t in np.arange(k)/k: out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return out+[P[-1]]
def tube(pts, r, n=10, k=6, flat=1, round_=False):
    r = r if hasattr(r, '__len__') else [r]*len(pts)
    S = spline([(*p, q) for p, q in zip(pts, r)], k); P = [s[:3] for s in S]; q = [s[3] for s in S]
    T = [P[min(i+1, len(P)-1)]-P[max(i-1, 0)] for i in range(len(P))]; T = [t/np.linalg.norm(t) for t in T]
    if round_:
        A = [(cos(a), sin(a)) for a in (.35, .8, 1.2)]
        P = [P[0]-T[0]*q[0]*c for c, s in A]+P+[P[-1]+T[-1]*q[-1]*c for c, s in A[::-1]]
        q = [q[0]*s for c, s in A]+q+[q[-1]*s for c, s in A[::-1]]; T = [T[0]]*3+T+[T[-1]]*3
    u = np.cross(T[0], (0, 0, 1)); u = np.array((0, 1., 0)) if np.linalg.norm(u) < .1 else u; rings = []
    for p, t, a in zip(P, T, q):
        u = u-t*u.dot(t); u /= np.linalg.norm(u); v = np.cross(t, u)
        rings.append([p+a*(u*cos(h)+flat*v*sin(h)) for h in np.arange(n)*2*pi/n])
    return loft(rings)
def ball(c, r, n=16, rot=None):
    r = r if hasattr(r, '__len__') else (r,)*3
    Rg = [[(r[0]*sin(a)*cos(h), r[1]*sin(a)*sin(h), r[2]*cos(a)) for h in np.arange(n)*2*pi/n] for a in np.linspace(.06, pi-.06, n//2+2)]
    V, F = loft(Rg); M = Matrix.Translation(c) @ (rot or Matrix()); return [tuple(M @ Vector(v)) for v in V], F
def lathe(prof, c=(0, 0, 0), axis='y', n=36, a0=0, a1=2*pi):
    full = abs(a1-a0-2*pi) < 1e-6; A = np.linspace(a0, a1, n, endpoint=not full)
    f = (lambda r, h, a: (r*cos(a), h, r*sin(a))) if axis == 'y' else (lambda r, h, a: (h, r*cos(a), r*sin(a))) if axis == 'x' else (lambda r, h, a: (r*cos(a), r*sin(a), h))
    V = [tuple(np.add(c, f(r, h, a))) for a in A for r, h in prof]; m = len(prof)
    return V, [(i*m+j, i*m+j+1, ((i+1) % n)*m+j+1, ((i+1) % n)*m+j) for i in range(n if full else n-1) for j in range(m-1)]
def cyl(p0, p1, r, n=14): return tube([p0, p1], r, n)

G = {}
def put(g, m, *vf):
    for V, F in vf:
        a = G.setdefault((g, m), [[], []]); o = len(a[0]); a[0].extend(V); a[1].extend([tuple(i+o for i in f) for f in F])
def flush(g, parent=None, loc=(0, 0, 0), sharp=38):
    out = []
    for k in [k for k in G if k[0] == g]:
        V, F = G.pop(k); me = bpy.data.meshes.new(g); me.from_pydata(V, [], F)
        bm = bmesh.new(); bm.from_mesh(me)
        if g not in ('st', 'leaf'): bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me); bm.free()
        me.polygons.foreach_set('use_smooth', [True]*len(me.polygons)); me.set_sharp_from_angle(angle=radians(sharp))
        me.materials.append(k[1]); o = bpy.data.objects.new(g, me); link(o); o.parent = parent; o.location = loc; out.append(o)
    return out
def empty(name, parent=None, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, None); link(o); o.parent = parent; o.location = loc; return o
TXT = []
def text(s, m, loc, w, h, rot=(pi/2, 0, 0), parent=None, bold=.012, ext=.01):
    c = bpy.data.curves.new(s, 'FONT'); c.body = s; c.align_x = c.align_y = 'CENTER'; c.extrude = ext; c.offset = bold; c.resolution_u = 4
    c.materials.append(m); o = bpy.data.objects.new(s, c); link(o); o.location = loc; o.rotation_euler = rot; o.parent = parent; TXT.append((o, w, h)); return o
def light(kind, loc, e, col, parent=None, rot=(0, 0, 0), **k):
    l = bpy.data.lights.new(kind, kind); l.energy = e; l.color = col
    for a, b in k.items(): setattr(l, a, b)
    o = bpy.data.objects.new(kind, l); link(o); o.location = loc; o.rotation_euler = rot; o.parent = parent; o.visible_camera = False; return o

# ---- materials
yel = mat('yel', (.95, .57, .008), .28, coat=.6); canvas = mat('canvas', (.92, .57, .02), .6, vary=.16, scale=5, bump=.35)
blk = mat('blk', (.012, .012, .014), .22, coat=.8); rub = mat('rub', (.02, .02, .021), .75, bump=.2, scale=40); dark = mat('dark', (.035, .035, .038), .5)
chrome = mat('chrome', (.75, .75, .76), .16, 1); steel = mat('steel', (.42, .42, .43), .38, .8); red = mat('red', (.52, .018, .02), .34, vary=.2, scale=8)
hl = mat('hl', (1, .84, .58), emit=9); bulb = mat('bulb', (1, .92, .75), emit=60); amber = mat('amber', (1, .28, .02), .2, emit=1.6); redlamp = mat('redl', (.9, .02, .01), .2, emit=2)
mirror = mat('mirror', (.8, .82, .85), .03, 1); plate = mat('plate', (.95, .65, .04), .4, emit=.25); ink = mat('ink', (.01, .01, .01), .5); white = mat('white', (.62, .62, .6), .5)
skin = mat('skin', (.29, .135, .07), .5); skin2 = mat('skin2', (.4, .2, .11), .5); hair = mat('hair', (.012, .01, .009), .45); khaki = mat('khaki', (.50, .37, .19), .8, vary=.18, scale=9, bump=.5)
trouser = mat('trouser', (.085, .062, .04), .85, vary=.2); leather = mat('leather', (.06, .03, .015), .5); decal = mat('decal', (1, .75, .1), .5, emit=.5); led = mat('led', (1, .04, .02), emit=6)
def glassmat():
    m = bpy.data.materials.new('glass'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); a = nt.nodes.new
    o, mx, t, g, f = a('ShaderNodeOutputMaterial'), a('ShaderNodeMixShader'), a('ShaderNodeBsdfTransparent'), a('ShaderNodeBsdfGlossy'), a('ShaderNodeFresnel')
    t.inputs[0].default_value = (.93, .96, .95, 1); g.inputs['Roughness'].default_value = .02; f.inputs[0].default_value = 1.35
    L = nt.links.new; L(f.outputs[0], mx.inputs[0]); L(t.outputs[0], mx.inputs[1]); L(g.outputs[0], mx.inputs[2]); L(mx.outputs[0], o.inputs[0]); return m
glass = glassmat()

# ---- auto rickshaw (local frame: +x forward, z=0 road)
auto = empty('auto'); body = empty('body', auto)
A = lambda m, *vf: put('auto', m, *vf)
se = lambda c, n: (1 if c >= 0 else -1)*abs(c)**(2/n)
KZ = [.46, .52, .66, .82, .97, 1.0, 1.55]
def shell(z, t, off=0):
    xf = np.interp(z, KZ, [1.10, 1.165, 1.20, 1.18, 1.115, 1.09, .83]); w = np.interp(z, KZ, [.40, .44, .50, .55, .585, .585, .57]); xb = np.interp(z, KZ, [.76, .75, .74, .74, .74, .74, .56])
    return np.array((xb+(xf-xb+off)*se(cos(t), 2.7), (w+off)*se(sin(t), 2.7), z))
half = np.linspace(-pi/2, pi/2, 41)
band = lambda z0, z1, t0, t1, off=0, k=8, n=30: loft([[shell(z, t, off) for t in np.linspace(t0, t1, n)] for z in np.linspace(z0, z1, k)], False, False, False)
A(yel, loft([[shell(z, t) for t in half] for z in (.46, .475, .49, .52, .56, .61, .66, .74, .82, .90, .95, .975, .985)]))
A(blk, band(.462, .575, -pi/2, pi/2, .006), band(.945, .995, -pi/2, pi/2, .008))
T = .98
A(yel, band(.985, 1.55, -pi/2, -T), band(.985, 1.55, T, pi/2), band(1.47, 1.57, -T, T, .002))
A(glass, band(1.0, 1.475, -T, T, -.004))
rim_ = [shell(z, -T, .004) for z in np.linspace(1.0, 1.47, 5)]+[shell(1.47, t, .004) for t in np.linspace(-T, T, 14)[1:-1]]+[shell(z, T, .004) for z in np.linspace(1.47, 1.0, 5)]
A(blk, band(1.395, 1.472, -T, T, .003)); A(rub, tube(rim_, .011, 8, 3), tube([shell(1.004, t, .004) for t in np.linspace(-T, T, 14)], .012, 8, 3))
A(ink, tube([shell(1.0, .22, .032), shell(1.045, .02, .026), shell(1.09, -.16, .022)], .008, 8), tube([shell(1.045, .10, .013), shell(1.09, -.16, .013), shell(1.135, -.50, .013)], .0085, 8), ball(shell(1.0, .22, .02), .024))
for s in (-1, 1):
    A(yel, tube([(.735, s*.578, .98), (.56, s*.565, 1.53)], .02))
    c = shell(.735, s*.70); x = c[0]-.055; y = s*.355
    A(blk, lathe([(.0, -.10), (.112, -.10), (.112, .05), (.104, .066)], (x, y, .735), 'x'))
    A(chrome, lathe([(.106, .05), (.106, .078), (.094, .084), (.088, .07)], (x, y, .735), 'x'))
    A(hl, lathe([(.09, .068), (.07, .082), (.04, .09)], (x, y, .735), 'x')); A(bulb, lathe([(.04, .09), (.001, .093)], (x, y, .735), 'x'))
    c = shell(.86, s*.93); A(amber, ball(c, (.028, .036, .026))); A(blk, ball(c-(.008, 0, 0), (.028, .046, .036)))
    A(blk, tube([(.72, s*.585, 1.02), (.80, s*.68, 1.05), (.83, s*.74, 1.12)], .009), ball((.835, s*.76, 1.17), (.03, .062, .085)))
    A(mirror, ball((.822, s*.76, 1.17), (.022, .054, .076)))
# front fork, mudguard
FX, BX, BY = .985, -.92, .505
A(blk, lathe([(.225, -.075), (.245, -.07), (.252, 0), (.245, .07), (.225, .075)], (FX, 0, R), 'y', 26, radians(18), radians(172)))
for s in (-1, 1): A(steel, tube([(FX, s*.085, R), (FX-.05, s*.09, .34), (FX-.07, s*.09, .48)], .017)); A(steel, cyl((FX, s*.05, R), (FX, s*.1, R), .022))
# floor, toe board, sills
A(blk, box(.745, 0, .39, .035, .80, .19, .01))
V, F = box(.2, 0, .305, 1.12, 1.24, .06, .015); A(blk, ([(x, y*(1 if x < .15 else 1-.36*(x-.15)/.6), z) for x, y, z in V], F))
A(rub, box(.0, 0, .339, .66, 1.08, .008))
for s in (-1, 1): A(yel, tube([(-.34, s*.627, .315), (.15, s*.627, .315), (.75, s*.40, .32)], .008, 6, 5))
A(steel, box(-.4, 0, .24, 1.7, .5, .06, .01))
# rear body with real wheel arches and seat well
def solid(vf, name):
    me = bpy.data.meshes.new(name); me.from_pydata(vf[0], [], vf[1]); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); link(o); return o
rb = solid(prism([(-.33, .275), (-.31, .46), (-.40, .76), (-.50, .86), (-1.22, .86), (-1.295, .78), (-1.28, .42), (-1.2, .275)], -.65, .65, .028), 'rear')
cut = [solid(box(-.50, 0, .97, .92, 1.17, .94), 'c0')]+[solid(cyl((BX, s*.40, R+.01), (BX, s*.9, R+.01), .262, 40), 'c') for s in (-1, 1)]
for c in cut:
    b = rb.modifiers.new('b', 'BOOLEAN'); b.operation = 'DIFFERENCE'; b.solver = 'EXACT'; b.object = c
me = bpy.data.meshes.new_from_object(rb.evaluated_get(bpy.context.evaluated_depsgraph_get())); rb.modifiers.clear(); rb.data = me
for c in cut: bpy.data.objects.remove(c)
me.polygons.foreach_set('use_smooth', [True]*len(me.polygons)); me.set_sharp_from_angle(angle=radians(35)); me.materials.clear(); me.materials.append(blk); rb.parent = body
for s in (-1, 1):
    A(dark, lathe([(.258, s*.63), (.272, s*.657), (.286, s*.652)], (BX, 0, R+.01), 'y', 40, radians(-12+27), radians(180-15)))
    A(yel, box(-.80, s*.651, .775, .76, .006, .022)); A(redlamp, box(-1.29, s*.5, .62, .03, .12, .09, .01))
# seats
A(red, box(-.62, 0, .565, .56, 1.13, .15, .045))
for i in range(7): A(red, box(-.915, (i-3)*.158, .86, .11, .154, .50, .04, RY(-9)))
A(blk, box(-.33, 0, .47, .035, 1.14, .30, .008))
A(red, box(.10, 0, .60, .36, .52, .09, .035)); A(blk, box(.10, 0, .44, .30, .44, .24, .01))
A(red, box(-.10, 0, .87, .05, .46, .24, .022)); A(steel, *[tube([(-.06, s*.16, .56), (-.11, s*.16, .72), (-.115, s*.16, .9)], .011) for s in (-1, 1)])
# pillars, rails
A(blk, *[tube([(-.15, s*.60, .32), (-.15, s*.60, 1.0), (-.16, s*.585, 1.55)], .017) for s in (-1, 1)])
A(steel, tube([(-.15, -.60, .80), (-.15, .60, .80)], .013), tube([(-.15, -.60, .99), (-.15, .60, .99)], .013))
A(blk, *[tube([(.60, s*.565, 1.49), (.0, s*.59, 1.49), (-.62, s*.61, 1.49)], .014) for s in (-1, 1)])
A(blk, *[tube([(x, -.58, 1.49), (x, -.4, 1.62), (x, 0, 1.655), (x, .4, 1.62), (x, .58, 1.49)], .010) for x in (.3, -.16, -.6)])
A(steel, *[tube([(-.15, -.605, z), (-.30, -.612, z), (x, -.615, z)], .011) for z, x in ((.70, -.37), (.93, -.60))])
# canvas hood
KX = [-1.30, -1.285, -1.24, -1.14, -1.0, -.76, -.60, -.2, .4, .74, .88, .93]
def hood(x, n=33):
    w, ze, zt = (np.interp(x, KX, v) for v in ([.60, .615, .63, .64, .645, .645, .64, .635, .62, .60, .58, .565], [.84, .84, .84, .84, .84, .845, 1.47, 1.475, 1.48, 1.495, 1.51, 1.52], [1.12, 1.46, 1.565, 1.635, 1.67, 1.69, 1.70, 1.70, 1.69, 1.655, 1.62, 1.595]))
    sag = .004*cos((x+.16)*2*pi/.46)
    return [(x, w*se(cos(a), 4.5), ze+(zt+sag-ze)*se(sin(a), 4.5)) for a in np.linspace(pi, 0, n)]
HX = [-1.30, -1.285, -1.26, -1.24, -1.2, -1.14, -1.07, -1.0, -.88, -.76, -.72, -.68, -.64, -.60]+list(np.linspace(-.5, .74, 18))+[.80, .84, .88, .91, .93]
HR = [hood(x) for x in HX]; A(canvas, loft(HR, False)); 
for i in (0, -1): A(blk, tube([r[i] for r in HR[2:]], .009, 6, 1))
A(blk, tube(HR[-1][1:-1], .008, 6, 1))
for x in (-.60, .30, .84): A(canvas, tube([(p[0], p[1], p[2]+.003) for p in hood(x)[2:-2]], .007, 6, 1))
# handlebar, dash, meter
A(blk, tube([(.67, 0, .34), (.63, 0, .92)], .03), box(.625, 0, .955, .09, .17, .07, .025)); A(chrome, tube([(.62, -.33, .945), (.625, 0, .95), (.62, .33, .945)], .011))
for s in (-1, 1): A(rub, cyl((.62, s*.235, .945), (.62, s*.355, .945), .018)); A(chrome, tube([(.64, s*.22, .945), (.67, s*.27, .94), (.675, s*.35, .935)], .005, 6))
A(dark, box(.80, 0, 1.0, .16, .5, .045, .015)); A(blk, box(.70, .47, 1.09, .10, .14, .10, .012)); A(led, box(.755, .47, 1.10, .006, .085, .03))
A(plate, box(1.212, 0, .60, .012, .36, .10, .004)); text('MH 02 BR 4519', ink, (1.2195, 0, .60), .32, .055, (pi/2, 0, pi/2), body, .004, .001)
text('AAICHA ASHIRWAD', decal, (np.interp(1.433, KZ[-2:], [1.09, .83])+.005, 0, 1.433), .43, .05, (pi/2-.443, 0, pi/2), body, .004, .001)
for s in (-1, 1): text('MH 02 BR 4519', yel, (-.72, s*.6515, .70), .34, .045, (pi/2, 0, 0 if s < 0 else pi), body, .004, .001)

def face(g, h, sk, r=1, mou=True, yaw=0, hairm=None):
    M = Matrix.Translation(h) @ RZ(yaw) @ Matrix.Scale(r, 4); P = lambda m, vf: put(g, m, ([tuple(M @ Vector(v)) for v in vf[0]], vf[1])); hm = hairm or hair
    P(sk, loft([[(x+a*cos(t), b*sin(t), z) for t in np.arange(24)*2*pi/24] for z, x, a, b in [tuple(v) for v in spline([(-.112, .040, .020, .018), (-.098, .036, .044, .038), (-.07, .022, .067, .054), (-.035, .010, .082, .066), (.01, .003, .089, .074), (.05, 0, .091, .077), (.09, -.006, .075, .063), (.117, -.01, .02, .02)], 4)]]))
    P(sk, tube([(.09, 0, .02), (.105, 0, -.010), (.098, 0, -.020)], [.008, .0125, .011], 10, 4, round_=True))
    P(hm, ball((-.022, 0, .045), (.093, .083, .088), 22)); P(hm, tube([(.052, -.055, .085), (.078, 0, .10), (.052, .055, .085)], .02, 8, 4, round_=True))
    for s in (-1, 1):
        P(sk, ball((-.004, s*.079, -.002), (.018, .01, .028), 10)); P(white, ball((.079, s*.031, .018), (.011, .014, .008), 10)); P(ink, ball((.0875, s*.030, .018), (.005, .007, .007), 8))
        P(hm, tube([(.088, s*.014, .037), (.087, s*.034, .042), (.074, s*.052, .036)], .0045, 6, 4))
    P(leather, tube([(.085, -.022, -.055), (.094, 0, -.053), (.085, .022, -.055)], .0055, 6, 4))
    if mou: P(hm, tube([(.080, -.034, -.044), (.097, -.012, -.034), (.097, .012, -.034), (.080, .034, -.044)], [.004, .009, .009, .004], 8, 4))
def torso(g, m, rows): put(g, m, loft([[(x+a*cos(h), b*sin(h), z) for h in np.arange(20)*2*pi/20] for x, z, a, b in [tuple(v) for v in spline(rows, 5)]]))
# driver
D = lambda m, *vf: put('auto', m, *vf)
torso('auto', khaki, [(.06, .645, .11, .155), (.05, .75, .115, .165), (.07, .92, .11, .172), (.10, 1.06, .105, .185), (.115, 1.13, .085, .165), (.125, 1.175, .055, .075)])
D(skin, tube([(.125, 0, 1.15), (.145, 0, 1.26)], .05)); face('auto', (.165, 0, 1.335), skin, 1.0)
D(khaki, tube([(.09, -.062, 1.185), (.15, -.058, 1.195), (.192, 0, 1.155), (.15, .058, 1.195), (.09, .062, 1.185)], .014, 8), box(.187, -.075, 1.03, .012, .07, .08, .004, RY(8)))
D(ink, *[ball((.186+.002*i, 0, 1.12-.07*i), .006, 8) for i in range(4)])
for s in (-1, 1):
    D(khaki, tube([(.105, s*.15, 1.115), (.13, s*.205, 1.09), (.235, s*.275, .985), (.30, s*.298, .935)], [.05, .06, .052, .05], 14, round_=True))
    D(skin, tube([(.27, s*.29, .955), (.34, s*.305, .925), (.46, s*.302, .935), (.565, s*.295, .963)], [.036, .038, .031, .024], 12, round_=True))
    D(skin, ball((.59, s*.295, .968), (.042, .040, .021), 12, RY(12)))
    for i in range(4): D(skin, tube([(.606, s*(.265+.02*i), .972), (.638, s*(.265+.02*i), .963), (.645, s*(.265+.02*i), .938), (.625, s*(.265+.02*i), .921)], [.0105, .0105, .0095, .008], 8, 4, round_=True))
    D(skin, tube([(.575, s*.262, .96), (.60, s*.246, .945), (.622, s*.245, .925)], .0105, 8, 4, round_=True))
    D(trouser, tube([(.06, s*.085, .70), (.28, s*.125, .725), (.47, s*.165, .725), (.52, s*.17, .67), (.475, s*.17, .52), (.44, s*.17, .405)], [.088, .082, .066, .062, .056, .052], 14))
    D(skin, tube([(.44, s*.17, .42), (.45, s*.17, .375)], .032)); D(leather, tube([(.42, s*.17, .366), (.50, s*.172, .368), (.60, s*.178, .358)], [.032, .038, .026], 10, flat=.7, round_=True))
flush('auto', body)
light('AREA', (.45, 0, 1.46), 3.2, (1, .72, .45), body, (0, radians(-15), 0), size=.5); light('AREA', (-.45, 0, 1.45), 3, (1, .7, .42), body, size=.6)
for s in (-1, 1): light('SPOT', (1.32, s*.355, .735), 2400, (1, .72, .40), body, (0, radians(-72), 0), spot_size=radians(88), spot_blend=1, shadow_soft_size=.09)
def wheel(name, loc):
    e = empty(name, auto, loc); P = lambda m, *vf: put('wh', m, *vf)
    P(rub, lathe([(.128, -.045), (.15, -.054), (.185, -.053), (.203, -.042), (.21, -.02), (.21, .02), (.203, .042), (.185, .053), (.15, .054), (.128, .045)], n=48))
    P(rub, *[box(.2068*cos(a), y, .2068*sin(a), .006, .026, .014, 0, RY(-a*180/pi)) for a in np.arange(32)*pi/16 for y in (-.022, .022)])
    for s in (-1, 1):
        P(steel, lathe([(.134, s*.046), (.126, s*.05), (.118, s*.036), (.10, s*.024), (.07, s*.03), (.05, s*.04), (.001, s*.042)], n=40)); P(chrome, lathe([(.036, s*.038), (.034, s*.058), (.001, s*.062)], n=20))
        P(ink, *[ball((.094*cos(a), s*.026, .094*sin(a)), (.021, .006, .013), 10, RY(90-a*180/pi)) for a in np.arange(6)*pi/3]); P(chrome, *[ball((.055*cos(a), s*.041, .055*sin(a)), .007, 8) for a in np.arange(5)*2*pi/5])
    flush('wh', e); return e
wheels = [wheel('fw', (FX, 0, R))]+[wheel('rw', (BX, s*BY, R)) for s in (-1, 1)]
A(steel, cyl((BX, -.45, R), (BX, .45, R), .025)); flush('auto', body)

# ---- street
S = lambda m, *vf: put('st', m, *vf)
YK, YF, YO, YOF = 2.1, 5.6, -7.2, -10.4; XA, XB = -125, 62
def road():
    m = mat('road', (.022, .022, .026)); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); a = nt.nodes.new; L = nt.links.new
    tc = a('ShaderNodeTexCoord'); n1, n2, n3 = (a('ShaderNodeTexNoise') for _ in range(3)); L(tc.outputs['Object'], n1.inputs[0]); L(tc.outputs['Object'], n2.inputs[0]); L(tc.outputs['Object'], n3.inputs[0])
    n1.inputs['Scale'].default_value = .55; n1.inputs['Detail'].default_value = 4; n2.inputs['Scale'].default_value = 70; n2.inputs['Detail'].default_value = 3; n3.inputs['Scale'].default_value = 5
    r = a('ShaderNodeMapRange'); L(n1.outputs[0], r.inputs[0]); r.inputs[1].default_value = .43; r.inputs[2].default_value = .58; r.inputs[3].default_value = .05; r.inputs[4].default_value = .27; L(r.outputs[0], b.inputs['Roughness'])
    q = a('ShaderNodeMapRange'); L(n1.outputs[0], q.inputs[0]); q.inputs[1].default_value = .44; q.inputs[2].default_value = .58; q.inputs[3].default_value = .03; q.inputs[4].default_value = .5
    bu = a('ShaderNodeBump'); bu.inputs['Distance'].default_value = .006; L(q.outputs[0], bu.inputs['Strength']); L(n2.outputs[0], bu.inputs['Height']); L(bu.outputs[0], b.inputs['Normal'])
    c = a('ShaderNodeMapRange'); L(n3.outputs[0], c.inputs[0]); c.inputs[3].default_value = .022; c.inputs[4].default_value = .065; L(c.outputs[0], b.inputs['Base Color']); b.inputs['Specular IOR Level'].default_value = .75; return m
put('road', road(), ([(XA, YO, 0), (XB, YO, 0), (XB, YK, 0), (XA, YK, 0)], [(0, 1, 2, 3)])); flush('road')
ground = mat('ground', (.05, .045, .045), .9); S(ground, ([(-400, -400, -.03), (400, -400, -.03), (400, 400, -.03), (-400, 400, -.03)], [(0, 1, 2, 3)]))
paint = mat('paint', (.5, .5, .47), .35, vary=.45, scale=12); kb = mat('kb', (.02, .02, .02), .4, vary=.3); ky = mat('ky', (.78, .47, .02), .4, vary=.35, scale=7)
pave = mat('pave', (.19, .15, .135), .3, vary=.35, scale=3, bump=.3); joint = mat('joint', (.05, .045, .045), .6); conc = mat('conc', (.27, .25, .24), .8, vary=.35, scale=2)
S(paint, *[box(x, -2.6, .004, 2, .12, .004) for x in np.arange(XA+2, XB, 5)])
S(paint, box((XA+XB)/2, 1.72, .004, XB-XA, .09, .004))
for i, x in enumerate(np.arange(XA, XB, .75)): S((kb, ky)[i % 2], box(x, YK+.09, .09, .74, .18, .20), box(x, YO-.09, .09, .74, .18, .20))
S(pave, box((XA+XB)/2, (YK+YF)/2+.9, .085, XB-XA, YF-YK+1.6, .17), box((XA+XB)/2, YO-2.4, .085, XB-XA, 4.6, .17))
S(joint, *[box(x, (YK+YF)/2+.09, .1705, .012, YF-YK-.18, .003) for x in np.arange(-70, 45, .6)], *[box(-15, y, .1705, 120, .012, .003) for y in np.arange(YK+.6, YF, .6)])

walls = [mat('w%d' % i, c, .8, vary=.38, scale=.9) for i, c in enumerate([(.52, .36, .22), (.24, .36, .38), (.55, .28, .22), (.44, .42, .36), (.30, .37, .25), (.42, .30, .42), (.60, .46, .24)])]
trim = mat('trim', (.55, .5, .43), .7, vary=.3, scale=2); inner = mat('inner', (.62, .50, .34), .7); wood = mat('wood', (.2, .09, .035), .5, vary=.3)
wins = [mat('win%d' % i, c, .3, emit=e, sample=False) for i, (c, e) in enumerate([((1, .60, .24), 2.2), ((1, .72, .40), 1.6), ((1, .48, .16), 1.3), ((.65, .80, 1), 1.1)])]
wdark = mat('wdark', (.03, .035, .05), .08); curtain = mat('curtain', (.55, .2, .1), .9, emit=.25, sample=False); shut = mat('shut', (.25, .28, .3), .45, .5)
goods = [mat('g%d' % i, c, .5) for i, c in enumerate([(.5, .07, .05), (.07, .15, .36), (.65, .40, .09), (.10, .26, .12), (.62, .56, .46), (.36, .09, .22), (.10, .30, .32), (.52, .20, .07)])]
tubel = mat('tubel', (1, .85, .62), emit=9, sample=False)
SG = {k: (mat('sb'+k, b, .4, emit=eb), mat('st'+k, t, .4, emit=et, sample=False)) for k, b, eb, t, et in [
    ('r', (.55, .012, .012), 1.1, (1, .85, .35), 4), ('y', (1, .62, .06), 1.9, (.35, .005, .005), 0), ('b', (.01, .06, .42), 1.2, (1, .97, .9), 4), ('g', (.005, .22, .07), 1.1, (1, .95, .6), 4), ('w', (1, .88, .68), 1.9, (.45, .01, .01), 0), ('o', (.8, .10, .003), .95, (1, .95, .8), 4.5), ('p', (.28, .015, .25), 1.2, (1, .85, .6), 4)]}
def goodsrow(kind, u, y, z, w, d, sg):
    x = u-w/2
    while x < u+w/2-.06:
        a, h = {'b': (rng.uniform(.03, .07), rng.uniform(.2, .3)), 'c': (rng.uniform(.24, .34), rng.uniform(.08, .28)), 'j': (rng.uniform(.13, .2), rng.uniform(.17, .27))}.get(kind, (rng.uniform(.05, .15), rng.uniform(.08, .26)))
        if kind == 'j': S(goods[rng.integers(8)], lathe([(0, 0), (a*.44, 0), (a*.46, h*.8), (a*.36, h*.86)], (x+a/2, y, z), 'z', 12)); S(steel, lathe([(a*.38, h*.85), (a*.38, h), (0, h)], (x+a/2, y, z), 'z', 12))
        elif rng.random() < .9: S(goods[rng.integers(8)], box(x+a/2, y, z+h/2, a*.93, d, h))
        x += a
def shop(u, w, name, col, kind, sg):
    Yv = (lambda v: YF-v) if sg > 0 else (lambda v: YOF+v)
    B = lambda m, x, v, z, sx, sv, sz: S(m, box(x, Yv(v), z, sx, sv, sz))
    z0 = .17; B(trim, u, -.95, z0+.05, w, 2.1, .1); bm, tm = SG[col]
    B(steel, u, .13, 3.12, w-.06, .26, .82); B(bm, u, .27, 3.12, w-.14, .03, .74)
    text(name, tm, (u, Yv(.295), 3.10), w*.84, .46, (pi/2, 0, 0 if sg > 0 else pi), None, .018, .012)
    if kind == 'x':
        B(shut, u, -.25, 1.4, w-.3, .04, 2.5)
        for z in np.arange(.3, 2.6, .11): B(shut, u, -.22, z, w-.3, .03, .035)
        return
    B(inner, u, -2.0, 1.45, w, .1, 2.6); 
    for s in (-1, 1):
        B(inner, u+s*(w/2-.03), -1, 1.45, .06, 2, 2.6)
        for v, z, a, h in ((-.45, 1.75, .42, .58), (-1.0, 1.85, .34, .44), (-1.02, 1.32, .36, .3), (-.5, 1.12, .3, .36)): B(wood, u+s*(w/2-.07), v, z, .02, a+.05, h+.05); B(goods[rng.integers(8)], u+s*(w/2-.085), v, z, .015, a, h)
    for i, z in enumerate((.75, 1.2, 1.65, 2.1)):
        B(wood, u, -1.72, z, w-.3, .42, .03); goodsrow('j' if kind == 'f' and i > 0 else kind, u, Yv(-1.7), z+.015, w-.4, .3, sg)
    B(wood, u+.35, -.35, .72, w-1.3, .5, .92); B(trim, u+.35, -.35, 1.2, w-1.2, .58, .05); goodsrow('f', u+.35, Yv(-.35), 1.225, w-1.6, .3, sg)
    B(tubel, u, -.9, 2.66, 1.2, .05, .04)
    if kind == 'c':
        for i in range(6): B(goods[rng.integers(8)], u-w/2+.4+i*(w-.8)/5, -.12, 2.05, .36, .05, .62)
        B(steel, u, -.12, 2.4, w-.3, .02, .02)
    if kind == 'f':
        for i in range(5): S(steel, lathe([(.0, 0), (.09, 0), (.1, .2), (.07, .24), (0, .25)], (u-.6+i*.32, Yv(-.12), 1.225), 'z', 12))
    if rng.random() < .55 or kind == 'f':
        for i in range(int(w/.35)):
            x = u-w/2+.17+i*.35; m = (goods[0], goods[4])[i % 2] if col in 'rwy' else (goods[1], goods[4])[i % 2]; ya, yb = Yv(.10), Yv(1.05)
            S(m, ([(x-.175, ya, 2.70), (x+.175, ya, 2.70), (x+.175, yb, 2.36), (x-.175, yb, 2.36), (x+.175, yb, 2.22), (x-.175, yb, 2.22)], [(0, 1, 2, 3), (3, 2, 4, 5)]))
    if sg > 0 or u < -20: light('AREA', (u, Yv(-.45), 2.6), 75, (1, .68, .36), None, (radians(-38*sg), 0, 0), shape='RECTANGLE', size=w*.7, size_y=.5)
def building(x0, w, shops, wm, sg, seed):
    Yv = (lambda v: YF-v) if sg > 0 else (lambda v: YOF+v); B = lambda m, x, v, z, sx, sv, sz: S(m, box(x, Yv(v), z, sx, sv, sz))
    c = x0+w/2; B(wm, c, -4, 6.75, w, 8, 6.4); B(wm, c, -5.1, 1.8, w, 6, 3.5); B(trim, c, .06, 3.62, w+.06, .3, .14); B(trim, c, .05, 9.75, w+.1, .34, .16); B(wm, c, -.1, 10.2, w, .2, .8); B(trim, c, -.1, 10.63, w+.05, .3, .07)
    k = len(shops); sw = (w-.3)/k
    for i in range(k+1): B(wm, x0+.15+i*sw if 0 < i < k else (x0+.12 if i == 0 else x0+w-.12), -1.0, 1.8, .24, 2.1, 3.55)
    for i, (n, col, kind) in enumerate(shops): shop(x0+.15+(i+.5)*sw, sw-.24, n, col, kind, sg)
    nb = max(2, int(w/2.2)); bw = w/nb
    for fl in (0, 1):
        z = 3.7+fl*3.05; B(trim, c, .03, z+3.0, w, .1, .08)
        for i in range(nb):
            u = x0+(i+.5)*bw; g = wins[rng.choice(4, p=[.4, .3, .2, .1])] if rng.random() < .68 else wdark
            if (i+fl+seed) % 2 == 0:
                B(trim, u, .02, z+1.12, 1.24, .1, 2.24); B(g, u, .06, z+1.1, 1.06, .04, 2.05); B(wood, u, .085, z+1.1, .06, .03, 2.05); B(wood, u, .085, z+.45, 1.06, .02, .8)
                bl = bw*.94; B(trim, u, .5, z-.02, bl, 1.0, .12)
                for zz in (.98, .16): B(dark, u, .96, z+zz, bl, .045, .045); [B(dark, u+s*(bl/2-.03), .5, z+zz, .04, .95, .04) for s in (-1, 1)]
                for x in np.linspace(u-bl/2+.03, u+bl/2-.03, int(bl/.13)): B(dark, x, .96, z+.52, .018, .018, .9)
                for v in np.linspace(.1, .85, 6): [B(dark, u+s*(bl/2-.03), v, z+.52, .018, .018, .9) for s in (-1, 1)]
                B(trim, u, .42, z+2.45, bl, .85, .07)
                if rng.random() < .6:
                    B(steel, u, .80, z+1.95, bl*.9, .01, .01); x = u-bl*.38
                    while x < u+bl*.3: a = rng.uniform(.3, .5); hh = rng.uniform(.45, .85); B(goods[rng.integers(8)], x+a/2, .80, z+1.94-hh/2, a*.9, .015, hh); x += a
                if rng.random() < .6: S(goods[7], lathe([(0, 0), (.10, 0), (.14, .22), (0, .22)], (u+bl*.3, Yv(.7), z+.05), 'z', 12)); S(leafm, ball((u+bl*.3, Yv(.7), z+.42), (.2, .2, .22), 8))
            else:
                B(trim, u, .03, z+1.45, 1.42, .1, 1.4); B(g, u, .075, z+1.45, 1.26, .03, 1.24)
                if g is not wdark: [B(curtain, u+s*.5, .093, z+1.45, .24, .01, 1.22) for s in (-1, 1)]
                for x in (-.21, .21): B(wood, u+x, .10, z+1.45, .045, .02, 1.24)
                B(wood, u, .10, z+1.75, 1.26, .02, .04); B(trim, u, .28, z+2.28, 1.7, .55, .07)
                if rng.random() < .45: B(white, u+.1, .28, z+.42, .78, .3, .52); S(dark, cyl((u, Yv(.43), z+.42), (u, Yv(.445), z+.42), .2))
    if sg > 0:
        for xs, d in ((x0, -1), (x0+w, 1)):
            for fl in (0, 1):
                for v in (-1.6, -4.2): B(trim, xs+d*.02, v, 5.1+fl*3.05, .08, 1.15, 1.35); B(wins[(seed+fl) % 3] if (seed+fl+(v < -2)) % 3 else wdark, xs+d*.065, v, 5.1+fl*3.05, .02, .98, 1.18); B(wood, xs+d*.08, v, 5.1+fl*3.05, .02, .05, 1.18); B(trim, xs+d*.2, v, 5.9+fl*3.05, .4, 1.4, .06)
    S(dark, cyl((x0+.12, Yv(.1), .2), (x0+.12, Yv(.1), 9.6), .05, 8))
    if seed % 2: S(ink, lathe([(0, 0), (.6, 0), (.62, .9), (.5, 1.05), (.2, 1.15), (0, 1.15)], (c+1, Yv(-2.5), 10.4), 'z', 20))
leafm = mat('leaf', (.035, .10, .025), .5)
nt = leafm.node_tree; ge = nt.nodes.new('ShaderNodeNewGeometry'); rr = nt.nodes.new('ShaderNodeValToRGB'); rr.color_ramp.elements[0].color = (.02, .07, .015, 1); rr.color_ramp.elements[1].color = (.10, .19, .04, 1)
nt.links.new(ge.outputs['Random Per Island'], rr.inputs[0]); nt.links.new(rr.outputs[0], next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
NM = [('TARA TAILORS', 'r', 'c'), ('VADA PAV', 'y', 'f'), ('BOOK DEPOT', 'b', 'b'), ('CHAI & SNACKS', 'o', 'f'), ('SHREE MEDICAL', 'w', 'g'), ('MOBILE REPAIR', 'p', 'g'), ('LASSI CENTRE', 'g', 'f'), ('KIRANA STORE', 'y', 'g'), ('HAIR SALON', 'b', 'g'), ('SAREE HOUSE', 'p', 'c'), ('SWEET MART', 'r', 'f'), ('JUICE CORNER', 'g', 'f'), ('WATCH WORKS', 'w', 'x'), ('MUSIC HOUSE', 'o', 'g')]
# near row: (x0, width, first name index, shops); gaps between rows show the sky
NEAR = [(23.9+6.6, 8.6, 4), (15.2, 8.8, 2), (6.2, 8.8, 0), (-5.4, 8.8, 12), (-14.4, 8.8, 10), (-23.4, 8.8, 8), (-35, 8.8, 0), (-44, 8.8, 2), (-53, 8.8, 6), (-64.5, 8.8, 4), (-73.5, 8.8, 10), (-82.5, 8.8, 12), (-94, 8.8, 8), (-103, 8.8, 2), (-112, 8.8, 6), (39.3, 8.8, 6), (48.3, 8.8, 8)]
for i, (x, w, n) in enumerate(NEAR): building(x, w, [NM[n], NM[n+1]], walls[i*3 % 7], 1, i)
for i, x in enumerate(np.arange(-122, 50, 9.6)): building(x, 8.8, [NM[(2*i+5) % 14], NM[(2*i+6) % 14]], walls[(i*2+1) % 7], -1, i)
far = mat('far', (.10, .08, .11), .9, emit=.035, ecol=(.85, .38, .55), sample=False)
fwin = [mat('fw%d' % i, c, .5, emit=e, sample=False) for i, (c, e) in enumerate([((1, .52, .18), .9), ((1, .66, .34), .6), ((1, .42, .14), .45), ((.5, .62, 1), .4)])]
def tower(x, y, w, d, h):
    S(far, box(x, y, h/2, w, d, h))
    for z in np.arange(1.8, h-1, 2.9):
        for a in np.arange(-w/2+1, w/2-.6, 1.9):
            if rng.random() < .55: S(fwin[rng.integers(4)], box(x+a, y-d/2-.03, z, .7, .05, 1))
        for a in np.arange(-d/2+1, d/2-.6, 1.9):
            if rng.random() < .55: S(fwin[rng.integers(4)], box(x+w/2+.03, y+a, z, .05, .7, 1))
for i in range(26): tower(-150-rng.uniform(0, 60), (-1)**i*rng.uniform(15, 75)-2.5, rng.uniform(8, 14), rng.uniform(6, 12), rng.uniform(16, 38))
for i in range(22): tower(-90+i*8, 48+rng.uniform(0, 25), rng.uniform(5, 8), 8, rng.uniform(8, 19))
for i in range(9): tower(-138-rng.uniform(0, 8), -42+i*9.5, 9, 7, (7.5, 9, 6.5, 8.5, 6, 7, 9.5, 7, 8)[i])
S(walls[0], box(-30, 15, 1.1, 170, .25, 2.2)); S(trim, box(-30, 15, 2.24, 170, .4, .1))
S(pave, box(-30, 10, .06, 170, 9.8, .1))
# street clutter: bicycles, drums, crates, stools
drum, crate = mat('drum', (.02, .12, .42), .35), mat('crate', (.5, .06, .03), .5)
def bike(x, y, yaw):
    M = Matrix.Translation((x, y, .17)) @ RZ(yaw) @ RX(-7); P = lambda m, *vf: S(m, *[([tuple(M @ Vector(v)) for v in V], F) for V, F in vf])
    for a in (-.53, .53):
        P(rub, lathe([(.315, 0), (.33, .014), (.345, 0), (.33, -.014), (.315, 0)], (a, 0, .345), n=32)); P(chrome, lathe([(.30, .01), (.314, .01), (.314, -.01), (.30, -.01), (.30, .01)], (a, 0, .345), n=32), *[cyl((a-.3*cos(h), 0, .345-.3*sin(h)), (a+.3*cos(h), 0, .345+.3*sin(h)), .0025, 5) for h in np.arange(8)*pi/8])
        P(ink, lathe([(.37, -.03), (.375, 0), (.37, .03)], (a, 0, .345), n=16, a0=radians(20), a1=radians(165)))
    f = [(-.53, .345), (-.08, .30), (-.20, .80), (.36, .84), (.40, .70), (.53, .345)]
    P(ink, *[cyl((f[a][0], 0, f[a][1]), (f[b][0], 0, f[b][1]), .015, 8) for a, b in ((0, 1), (0, 2), (1, 2), (2, 3), (1, 4), (3, 5))], cyl((.36, 0, .84), (.33, 0, 1.0), .012, 8), tube([(.22, -.24, .99), (.33, -.1, 1.02), (.33, .1, 1.02), (.22, .24, .99)], .011, 8), ball((-.22, 0, .90), (.13, .075, .035), 12), cyl((-.2, 0, .8), (-.215, 0, .88), .012, 8), box(-.62, 0, .74, .36, .15, .015))
    P(chrome, lathe([(.09, -.03), (.09, -.025), (.02, -.025)], (-.08, 0, .30), n=20), cyl((-.08, -.03, .3), (.04, -.05, .18), .008, 6), cyl((-.08, .03, .3), (-.2, .05, .42), .008, 6)); P(steel, cyl((-.45, .02, .32), (-.38, .20, .02), .008, 6))
for x, y, a in ((24.6, 3.3, 4), (13.4, 3.2, 175), (1.6, 3.25, 3), (-8.4, 3.2, 178), (-28.2, 3.05, 5), (-40, 3.1, 176), (-52, 3.1, 4)): bike(x, y, a)
for x, y in ((27.6, 6.5), (28.2, 6.3), (14.7, 5.2), (-4.0+7.9, 6.2), (5.4, 6.4), (-5.8, 5.3), (-14.8, 5.2), (-25.9, 5.7), (-35.3, 5.2)): S(drum, lathe([(0, 0), (.27, 0), (.28, .03), (.28, .28), (.295, .30), (.28, .32), (.28, .58), (.295, .6), (.28, .62), (.28, .86), (.25, .89), (0, .88)], (x, y, .17 if y < 5.5 else .11), 'z', 24))
for x, y, k in ((29.6, 6.1, 4), (19.5, 5.2, 3), (10.7, 5.15, 4), (-1.0, 5.2, 3), (-18.8, 5.15, 4), (-30.7, 5.1, 3), (-39.5, 5.1, 4)):
    for i in range(k): S((crate, drum, goods[2])[(i+k) % 3], *[box(x, y+d, z+(.11 if y > 5.6 else .17)+i*.27, .46, t, h) for d, t, h, z in ((-.16, .02, .07, .22), (-.16, .02, .07, .05), (.16, .02, .25, .13))], *[box(x+q*.22, y, (.11 if y > 5.6 else .17)+i*.27+.13, .02, .34, .25) for q in (-1, 1)], box(x, y, (.11 if y > 5.6 else .17)+i*.27+.02, .46, .34, .02))
for x, y in ((21.2, 5.0-.1), (22.6, 4.75), (-29.8, 4.8), (12.6, 4.8), (-10.6, 4.8)): S(goods[7], lathe([(0, .43), (.16, .43), (.16, .40), (.15, .40)], (x, y, .17), 'z', 16), *[cyl((x+.11*cos(h), y+.11*sin(h), .59), (x+.16*cos(h), y+.16*sin(h), .17), .016, 6) for h in np.arange(4)*pi/2+.7])
# blade signs facing the oncoming camera
for x, s, k in ((-23.28, 'HOTEL', 'r'), (-43.88, 'CHEMIST', 'g'), (-64.38, 'CAFE', 'y'), (14.88, 'LODGE', 'b')):
    S(SG[k][0], box(x, YF-.75, 5.2, .12, .62, 2.6)); S(steel, box(x, YF-.3, 6.2, .05, .9, .05), box(x, YF-.3, 4.2, .05, .9, .05))
    for j, ch in enumerate(s): text(ch, SG[k][1], (x+.066, YF-.75, 6.25-(j+.5)*2.1/len(s)), .4, 1.6/len(s), (pi/2, 0, pi/2), None, .02, .006)
# lamps, cables, trees
lampm = mat('lampm', (1, .62, .28), emit=30, sample=False); pole = mat('pole', (.10, .11, .12), .45, .5)
LX = [x for x in np.arange(-120, 56, 16)]
for x in LX:
    for y, s in ((YK+.55, -1), (YO-.55, 1)):
        S(pole, tube([(x, y, .15), (x, y, 5.6), (x, y+s*.25, 6.5), (x, y+s*1.0, 6.95), (x, y+s*1.7, 7.0)], [.085, .06, .05, .045, .04], 10, 5), cyl((x, y, .15), (x, y, .75), .13)); S(pole, box(x, y+s*1.95, 7.0, .24, .62, .1, .03)); S(lampm, box(x, y+s*1.97, 6.94, .17, .48, .03)); S(pole, box(x, y, 6.0, .08, .9, .08))
        light('SPOT', (x, y+s*1.97, 6.88), 620, (1, .60, .27), spot_size=radians(140), spot_blend=.7, shadow_soft_size=.15)
wire = mat('wire', (.01, .01, .012), .6)
def cable(a, b, sag, r=.012): S(wire, tube([np.add(np.multiply(a, 1-t), np.multiply(b, t))-np.array((0, 0, 4*sag*t*(1-t))) for t in np.linspace(0, 1, 11)], r, 5, 2))
for a, b in zip(LX, LX[1:]):
    for j, dy in enumerate((-.4, -.15, .15, .4)): cable((a, YK+.55+dy, 6.05), (b, YK+.55+dy, 6.05), .35+.12*j); cable((a, YO-.55+dy, 6.05), (b, YO-.55+dy, 6.05), .4+.1*j)
    cable((a, YK+.55, 6.05), (b, YO-.55, 6.05), .45); cable((a+5, YF-.1, 8.8), (a+9, YOF+.1, 8.4), .7); cable((a, YK+.55, 6), (a+4, YF-.05, 6.9), .2)
bark = mat('bark', (.09, .06, .04), .9, vary=.4, scale=10, bump=.8)
put('trunk', bark, tube([(0, 0, 0), (.05, .02, 1.6), (-.05, 0, 3.2), (.1, .05, 4.6)], [.2, .14, .12, .07], 10), *[tube([(0, 0, 2.6+.3*i), (.6*cos(i*2.1), .5*sin(i*2.1), 3.6+.25*i), (1.3*cos(i*2.1), 1.0*sin(i*2.1), 4.3+.3*i)], [.08, .05, .025], 8) for i in range(5)])
LV, LF = [], []
for i in range(11):
    c = np.array((1.25*cos(i*2.1), .95*sin(i*2.1), 4.3+.17*i)) if i < 10 else np.array((0, 0, 5.4)); q = rng.uniform(.6, .95)
    for _ in range(620):
        d = rng.normal(size=3); d *= q*rng.uniform(.35, 1)**.5/np.linalg.norm(d); p = c+d*(1, 1, .7); u = rng.normal(size=3); u /= np.linalg.norm(u); v = np.cross(u, rng.normal(size=3)); v /= np.linalg.norm(v); k = len(LV); a = rng.uniform(.07, .12)
        LV += [tuple(p-u*a), tuple(p+v*a*.45), tuple(p+u*a), tuple(p-v*a*.45)]; LF.append((k, k+1, k+2, k+3))
put('leaf', leafm, (LV, LF)); tm = flush('trunk')+flush('leaf')
TX = [(x+7.2, YK+.75) for x in LX if x+7.2 not in ()]+[(x+9, YO-.8) for x in LX]
TX += [(28.6, 13.4), (4.2, 13.2), (-26, 13.3), (-55, 13)]
for i, (x, y) in enumerate(TX):
    for o in tm:
        d = o.copy(); link(d); d.location = (x, y, .12); d.rotation_euler.z = i*1.7; d.scale = (.85+.1*(i % 3),)*2+(.95+.12*(i % 3),)
    S(joint, box(x, y, .175, 1, .9, .02))
for o in tm: bpy.data.objects.remove(o)

def human(i, x, y, yaw, top, bot, sk, pose, h=1, saree=False, mou=True):
    g = 'hum'; e = empty('h%d' % i, None, (x, y, .17)); e.rotation_euler.z = radians(yaw); e.scale = (h,)*3; P = lambda m, *vf: put(g, m, *vf)
    torso(g, top, [(0, .78, .122, .185), (0, .84, .12, .18), (.0, 1.0, .108, .16), (.0, 1.2, .11, .17), (0, 1.35, .10, .18), (0, 1.42, .075, .14), (0, 1.47, .05, .06)])
    P(sk, tube([(0, 0, 1.43), (.01, 0, 1.55)], .048)); face(g, (.02, 0, 1.605), sk, 1, mou, 12 if i % 2 else -10)
    if saree:
        torso(g, bot, [(0, .02, .20, .22), (0, .3, .17, .19), (0, .7, .15, .175), (0, .95, .125, .165), (0, 1.02, .10, .14)]); P(bot, tube([(-.02, .17, 1.0), (.11, .05, 1.2), (.09, -.10, 1.40), (-.04, -.15, 1.43), (-.13, -.12, 1.1), (-.15, -.10, .75)], [.07, .075, .06, .055, .08, .09], 12, flat=.35)); P(hair, ball((-.085, 0, 1.60), .045, 12))
    for s in (-1, 1):
        if not saree: P(bot, tube([(0, s*.085, .90), (.01, s*.095, .5), (-.01, s*.10, .08)], [.08, .07, .06], 12))
        P(leather, tube([(-.05, s*.10, .035), (.05, s*.105, .04), (.16, s*.115, .028)], [.035, .042, .028], 10, flat=.75, round_=True))
        if pose == 'phone' and s < 0 or pose == 'cup': el, ha = (.06, s*.24, 1.12), (.27, s*.12, 1.22)
        elif pose == 'hip' and s > 0: el, ha = (-.08, s*.36, 1.14), (.03, s*.19, .98)
        else: el, ha = (-.02, s*.235, 1.12), (.05, s*.235, .86)
        sh = np.array((0, s*.175, 1.375)); el = np.array(el); ha = np.array(ha)
        P(top, tube([sh-(0, s*.035, 0), sh+(0, s*.02, -.03), sh*.3+el*.7], [.05, .055, .05], 12)); P(sk, tube([sh*.35+el*.65, el, ha*.6+el*.4, ha], [.038, .036, .031, .023], 10, round_=True)); P(sk, ball(tuple(ha+(ha-el)*.2), (.032, .024, .042), 10))
        if pose == 'phone' and s < 0: P(ink, box(ha[0]+.05, ha[1]+.02, ha[2]+.075, .012, .07, .14)); P(wins[3], box(ha[0]+.043, ha[1]+.02, ha[2]+.075, .004, .062, .128))
        if pose == 'cup' and s < 0: P(white, cyl((.32, 0, 1.21), (.32, 0, 1.30), .032))
    flush(g, e)
c1, c2, c3 = mat('jean', (.04, .07, .16), .85), mat('grey', (.12, .12, .13), .85), mat('beige', (.4, .32, .22), .85)
PPL = [(30.2, 3.9, -120, 0, c1, 'phone', 0), (28.0, 4.0, -80, 4, c2, 'cup', 0), (21.8, 4.2, -60, 5, 2, 'cup', 1), (20.9, 4.3, -130, 1, c3, 'hip', 0), (17.2, 4.1, -95, 3, c2, 'phone', 0), (11.6, 4.3, -70, 6, c2, 'hip', 0), (4.3, 3.7, -100, 7, 5, 'arm', 1), (-1.0, 4.4, -40, 4, c1, 'cup', 0), (-1.9, 4.2, 210, 2, c2, 'arm', 0), (-10, 4.0, -80, 1, c3, 'phone', 0), (-17.5, 4.2, -60, 0, 3, 'cup', 1), (-26.6, 3.7, -30, 4, c1, 'hip', 0), (-29, 4.2, -20, 6, c2, 'phone', 0), (-31.2, 3.5, 0, 7, 1, 'cup', 1), (-32.1, 3.8, -60, 3, c3, 'arm', 0), (-37.5, 3.8, -30, 2, c2, 'cup', 0), (-43, 4, -20, 0, c1, 'arm', 0), (-49, 3.7, 10, 5, 0, 'arm', 1)]
for i, (x, y, a, t, b, p, w) in enumerate(PPL): human(i, x, y, a, goods[t], goods[b] if w else b, (skin, skin2)[i % 2], p, .94 if w else .97+.02*(i % 4), bool(w), not w and i % 3 > 0)
flush('st')

bpy.context.view_layer.update()
for o, w, h in TXT: s = min(w/o.dimensions.x, h/o.dimensions.y); o.scale = (s, s, 1)

# ---- sky
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; nt = wd.node_tree; a = nt.nodes.new; L = nt.links.new; bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
tc, sp, ad, no, mp, rp = a('ShaderNodeTexCoord'), a('ShaderNodeSeparateXYZ'), a('ShaderNodeMath'), a('ShaderNodeTexNoise'), a('ShaderNodeMapping'), a('ShaderNodeValToRGB')
L(tc.outputs['Generated'], sp.inputs[0]); L(tc.outputs['Generated'], mp.inputs[0]); mp.inputs['Scale'].default_value = (1.3, 1.3, 7); L(mp.outputs[0], no.inputs[0]); no.inputs['Scale'].default_value = 2.2; no.inputs['Detail'].default_value = 6
ad.operation = 'MULTIPLY_ADD'; L(no.outputs[0], ad.inputs[0]); ad.inputs[1].default_value = .34; m2 = a('ShaderNodeMath'); m2.operation = 'SUBTRACT'; L(sp.outputs[2], m2.inputs[0]); m2.inputs[1].default_value = .17; L(m2.outputs[0], ad.inputs[2]); L(ad.outputs[0], rp.inputs[0])
e = rp.color_ramp.elements; e[0].position = 0; e[0].color = (1, .36, .07, 1); e[1].position = 1; e[1].color = (.035, .03, .13, 1)
for p, c in ((.10, (.95, .27, .10)), (.22, (.62, .16, .20)), (.38, (.28, .10, .28)), (.6, (.10, .055, .22))): k = e.new(p); k.color = (*c, 1)
L(rp.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 1

# ---- motion and camera
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); link(cam); sc.camera = cam; cam.data.lens = 31; cam.data.clip_end = 600; cam.rotation_mode = 'QUATERNION'
light('AREA', (1.2, -6.2, 5.2), 150, (.80, .74, 1), auto, (radians(48), 0, 0), size=4); light('AREA', (6.5, -2.5, 3.6), 140, (1, .86, .70), auto, (radians(65), 0, radians(68)), size=2.5)
prev = None
for f in range(1, N+1):
    t = (f-1)/FPS; d = SPEED*t; x = X0+d; u = (f-1)/(N-1); s = u*u*(3-2*u)*.75+u*.25
    auto.location.x = x; auto.keyframe_insert('location', frame=f)
    body.location.z = .004*sin(t*7.3)+.0025*sin(t*17.1+1); body.rotation_euler = (.005*sin(t*4.1), .004*sin(t*5.7+.6), 0)
    body.keyframe_insert('location', frame=f); body.keyframe_insert('rotation_euler', frame=f)
    for w in wheels: w.rotation_euler.y = d/R; w.keyframe_insert('rotation_euler', index=1, frame=f)
    ph = radians(24+66*s); D_ = 5.15+.6*s; P = Vector((x+D_*cos(ph), -D_*sin(ph), 1.22+.13*s)); tg = Vector((x+.05+.35*s, .1*(1-s), 1.10+.13*s))
    q = (tg-P).to_track_quat('-Z', 'Y')
    if prev and prev.dot(q) < 0: q.negate()
    prev = q; cam.location = P; cam.rotation_quaternion = q; cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_quaternion', frame=f)
for o in (auto, body, cam, *wheels):
    for l in o.animation_data.action.layers:
        for st in l.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    for k in fc.keyframe_points: k.interpolation = 'LINEAR'

# ---- render
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = W, H, 100, FPS; sc.frame_start, sc.frame_end = 1, N
cy = sc.cycles; cy.device = 'CPU'; cy.samples = 48; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .025; cy.use_denoising = True; cy.denoiser = 'OPENIMAGEDENOISE'
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 5, 2, 3, 2, 8; cy.sample_clamp_indirect = 4; cy.sample_clamp_direct = 30; cy.caustics_reflective = cy.caustics_refractive = False; cy.use_light_tree = True
r.use_motion_blur = True; r.motion_blur_shutter = .25; r.use_persistent_data = True
ng = bpy.data.node_groups.new('comp', 'CompositorNodeTree'); ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
rl, gl, go_ = ng.nodes.new('CompositorNodeRLayers'), ng.nodes.new('CompositorNodeGlare'), ng.nodes.new('NodeGroupOutput')
for k, v in {'Type': 'Bloom', 'Quality': 'High', 'Threshold': 1.6, 'Strength': .32, 'Size': .55, 'Maximum': 14, 'Clamp': True}.items(): gl.inputs[k].default_value = v
ng.links.new(rl.outputs['Image'], gl.inputs['Image']); ng.links.new(gl.outputs['Image'], go_.inputs[0]); sc.compositing_node_group = ng; r.use_compositing = True
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Punchy'; sc.view_settings.exposure = .68
r.image_settings.file_format = 'PNG'; r.filepath = '//build/f####.png' if bpy.data.filepath else 'build/f####.png'
sc.frame_set(1)
